# Third-party notices

The [MIT License](LICENSE) of Tiny RetinaFace covers its own source code. The
package also includes pretrained weights made by others.

## Pretrained weights

`tiny_retinaface/weights.onnx` contains an unmodified copy of `retinaface_mv1_0.25.onnx`
from [yakhyo/retinaface-pytorch v0.0.1](https://github.com/yakhyo/retinaface-pytorch/releases/tag/v0.0.1).

- **Model:** RetinaFace with a MobileNetV1 backbone (width multiplier 0.25)
- **Size:** 1,736,694 bytes
- **SHA-256:** `b7a7acab55e104dce6f32cdfff929bd83946da5cd869b9e2e9bdffafd1b7e4a5`

### Training data and commercial use

yakhyo/retinaface-pytorch is under the MIT License, but doesn't state separate
terms for its weights. Its training instructions use data with restrictions:

- **Images:** [WIDER FACE](http://shuoyang1213.me/WIDERFACE/), whose website lists
  a Creative Commons BY-NC-ND license.
- **Annotations:** the RetinaFace annotations from
  [InsightFace](https://github.com/deepinsight/insightface#license), which says
  they, and models trained with them, "are available for non-commercial research
  purposes only".

Tiny RetinaFace can't grant rights to the weights beyond what their authors
allow. If you plan to use them commercially, check these terms first.

### License of yakhyo/retinaface-pytorch

```
MIT License

Copyright (c) 2024 Yakhyokhuja Valikhujaev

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
