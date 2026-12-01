# EnhancedImage

A Flask image-processing demo that presents intermediate outputs from a sequence of PyWavelets and OpenCV transformations. The [filter pipeline](App.py) takes an uploaded image through wavelet decomposition and reconstruction, intensity adjustment, denoising, Canny edge detection and detail enhancement.

The denoising step calls OpenCV’s `fastNlMeansDenoisingColored`, a non-local means filter. The results view uses the historical label *Filtre de Wiener* for this output. The wavelet stage uses the biorthogonal `bior1.3` wavelet and passes its coefficients directly to the inverse transform.

The [upload form](templates/index.html) submits an image to Flask. The [results template](templates/results.html) presents the stages, and the application writes the original upload and generated files to `static/`.

<details>
<summary>Interface screenshots</summary>

![screen1](https://github.com/ikhlas1936/EnhancedImage/assets/129891260/b18c3bc3-0427-4a6e-81cc-8824701b4af4)

![Screen2](https://github.com/ikhlas1936/EnhancedImage/assets/129891260/5c825405-490a-4359-a036-b409a43f6a71)

![screen3](https://github.com/ikhlas1936/EnhancedImage/assets/129891260/ec08a51e-95eb-4ee2-b498-38bc9a82a5a0)

![screen4](https://github.com/ikhlas1936/EnhancedImage/assets/129891260/016c077e-2879-4a33-b9d4-ccbc47e2201a)

![screen5](https://github.com/ikhlas1936/EnhancedImage/assets/129891260/091b14e9-cc80-40a8-b6ad-0de2d4c76a1f)

</details>
