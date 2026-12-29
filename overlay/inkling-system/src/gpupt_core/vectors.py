"""Build a private, local Qwen3-Embedding slide index. NumPy is optional."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
from .evidence import SlideIndex
from .runtime import add_runtime_args, find_server, resolve_runtime_args, serve

INSTRUCTION = ("Instruct: Given a question about GPU architecture or programming, retrieve "
               "lecture slides that contain relevant definitions, code or worked examples.\nQuery: ")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(base):
    import json
    return hashlib.sha256(json.dumps([(d[0], d[1]) for d in base.docs],
                                     ensure_ascii=False).encode()).hexdigest()


class Encoder:
    def __init__(self, api, ctx=2048):
        self.api, self.ctx = api, ctx

    def batch(self, items):
        # Pre-tokenize so that a whole batch fits in one non-causal microbatch.
        group, size = [], 0
        for item in items:
            tokens = self.api("tokenize", content=item, add_special=True,
                              parse_special=False)["tokens"][:self.ctx-8]
            if not tokens:
                raise ValueError("Empty embedding input")
            if group and size + len(tokens) + 2 > self.ctx:
                yield from self._send(group)
                group, size = [], 0
            group.append(tokens)
            size += len(tokens) + 2
        if group:
            yield from self._send(group)

    def _send(self, group):
        import numpy as np
        raw = self.api("v1/embeddings", input=group, encoding_format="float")["data"]
        rows = sorted(raw, key=lambda x: x["index"])
        if [x["index"] for x in rows] != list(range(len(group))):
            raise ValueError("Incomplete or inconsistent embedding response")
        for row in rows:
            vector = np.asarray(row["embedding"], dtype=np.float32)
            if vector.ndim != 1 or not np.isfinite(vector).all() or not np.linalg.norm(vector):
                raise ValueError("Invalid embedding")
            yield vector / np.linalg.norm(vector)

    def query(self, text):
        return next(self.batch([INSTRUCTION + text.strip()]))


def build(base, encode, model, target):
    import numpy as np
    digest = signature(base)
    out = []
    for v in encode.batch(d[1] for d in base.docs):
        out.append(v)
        if len(out) % 100 == 0:
            print(f"Indexed {len(out)} / {len(base.docs)} slides", flush=True)
    if len(out) != len(base.docs):
        raise RuntimeError("Incomplete slide index")
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".npz.part")
    with temp.open("wb") as f:
        np.savez(f, vectors=np.stack(out), ids=[d[0] for d in base.docs], source=digest,
                 model=fingerprint(model), ctx=encode.ctx)
    temp.replace(target)


def load(base, path, model, ctx):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        if (str(data["source"]) != signature(base) or str(data["model"]) != fingerprint(model)
                or int(data["ctx"]) != ctx or data["ids"].tolist() != [d[0] for d in base.docs]):
            raise ValueError("Index mismatch. Rebuild using the same notes, model and context.")
        return data["vectors"], data["ids"].tolist()


def add_notes_args(parser):
    group = parser.add_argument_group("Optional course material")
    group.add_argument("--notes", type=Path, help="Course notes JSONL for recheck, consensus, grounded or retry")
    group.add_argument("--vectors", type=Path, help="Aligned .npz to enable hybrid retrieval")
    group.add_argument("--embedding-model", type=Path, help="The same embedding GGUF used to build --vectors")
    group.add_argument("--embedding-server", type=Path, help="Optional llama-server for encoding on CPU")
    group.add_argument("--dense-only", action="store_true", help="Use only cosine ranking with --vectors")


def validate_notes(args):
    if getattr(args, "vectors", None):
        if not args.notes or not args.embedding_model:
            raise ValueError("--vectors requires --notes and --embedding-model")
        if not args.embedding_server:
            args.embedding_server = find_server(cpu=True) or args.server
    elif any(getattr(args, k, None) for k in ("embedding_model", "embedding_server", "dense_only")):
        raise ValueError("Embedding options require --vectors")


def open_notes(args, runtime):
    """Keep the small query encoder off the answer GPU and start it only on demand."""
    validate_notes(args)
    if not getattr(args, "notes", None):
        return None
    base = SlideIndex(args.notes)
    if not getattr(args, "vectors", None):
        return base
    from .hybrid import HybridIndex
    try:
        vectors, ids = load(base, args.vectors, args.embedding_model, 2048)
    except ImportError as exc:
        raise ValueError("Install numpy for vector retrieval") from exc
    config = argparse.Namespace(server=args.embedding_server, model=args.embedding_model,
                                slots=1, ctx=2048, threads=args.threads, gpu_layers=0, cpu=True)
    encoder = None

    @lru_cache(maxsize=64)
    def query(text):
        nonlocal encoder
        if encoder is None:
            api = runtime.stack.enter_context(serve(config, embeddings=True))
            encoder = Encoder(api, config.ctx)
        return encoder.query(text)

    return HybridIndex(base, vectors, query, slide_ids=ids, dense_only=args.dense_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_runtime_args(parser)
    parser.set_defaults(ctx=2048, model=None, slots=1)
    args = parser.parse_args()
    if args.model is None or args.slots != 1 or args.ctx != 2048:
        parser.error("Provide --model with an embedding GGUF, one slot and --ctx 2048")
    if args.output.suffix.lower() != ".npz" or args.output.resolve() in (args.notes.resolve(), args.model.resolve()):
        parser.error("Choose a separate .npz output path")
    resolve_runtime_args(args)
    if not args.cpu:
        args.require_cuda = True
    base = SlideIndex(args.notes)
    with serve(args, embeddings=True) as api:
        build(base, Encoder(api, args.ctx), args.model, args.output)
    print(f"Indexed {len(base.docs)} slides in {args.output}")


if __name__ == "__main__":
    main()
