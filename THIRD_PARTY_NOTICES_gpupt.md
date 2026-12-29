# Third-party notices

## Course materials and datasets

The maintainer has confirmed permission to distribute the course materials included in this release, including the lecture handout, exam material and the two sets of textbook excerpts. The materials retain their original attribution and applicable terms. No additional downstream redistribution rights are granted here. See the [data guide](resources/README.md) for the scope of this release.

- The autumn 2026 GPU Architecture and Programming handout from the University of Chinese Academy of Sciences is the source for the lecture PDF, slide images, OCR, revision guides and lecture-based cards. See the [chapter index](resources/knowledge/README.md#章节索引).
- [UCAS-GPU-Study-Flow at b790246](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/tree/b790246f0941478d275ea3491ce6ea77ac0e525c) supplied the [exam compilation](resources/evaluation/exams/README.md) and the index used to prepare excerpts from *General-Purpose Graphics Processor Architecture* (2018) and *Programming Massively Parallel Processors* (4th edition). Source keys, book titles and locations are retained. The NVIDIA documentation cards identify their source URLs individually.
- The historical questions, development set and V9_EN comparison data draw on [GPU-Course-Lab](https://github.com/STEAVETM/GPU-Course-Lab). Its original questions, explanations and arrangement are for non-commercial study and research. Retain attribution and consult the [evaluation](resources/evaluation/README.md) and [training](resources/training/README.md) notes for details.

## UCAS-GPU-Study-Flow

The following files are adapted from [Wzhongkai/UCAS-GPU-Study-Flow at b790246](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/tree/b790246f0941478d275ea3491ce6ea77ac0e525c).

- `gpupt/course_checks.py` contains the bounded GPU exercise solvers from [src/course_checks.py](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/blob/b790246f0941478d275ea3491ce6ea77ac0e525c/src/course_checks.py) and their GPU-specific fallback checks from [src/course_reasoning.py](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/blob/b790246f0941478d275ea3491ce6ea77ac0e525c/src/course_reasoning.py). The latter are inlined, with semester date lookup omitted.
- `gpupt/course_parser.py` contains `parse` and its regular expressions from [src/search.py](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/blob/b790246f0941478d275ea3491ce6ea77ac0e525c/src/search.py). Only the imports used by this parser are included.

The Python code has been reformatted. The [upstream license](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/blob/b790246f0941478d275ea3491ce6ea77ac0e525c/LICENSE) applies to both files.

```text
MIT License

Copyright (c) 2026 Wzhongkai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
