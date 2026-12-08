# Public practice images

The ten PNGs in `public/` are the reference inputs for local experiments. Seven are camera, telescope or archival images. The other three are original test patterns designed for this assignment. Each file is an 8-bit RGB PNG. Grayscale subjects use identical R, G and B values.

We resized the seven source images with aspect ratio preserved using Lanczos resampling, converted them to RGB and saved them as PNGs without the original metadata. The dimensions below are width × height. The distributed PNG is the reference when calculating PSNR.

| File | Pixels | Subject and credit | Source and terms |
| --- | --- | --- | --- |
| 01_coffee.png | 384 × 256 | Coffee cup. Rachel Michetti, courtesy of Pikolo Espresso Bar. | [scikit-image coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee), [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| 02_camera.png | 287 × 287 | Photographer with camera. Lav Varshney. | [scikit-image camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera), [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| 03_astronaut.png | 320 × 320 | Eileen Collins. NASA Great Images in NASA. | [NASA photograph](https://flic.kr/p/r9qvLn), public domain per [scikit-image astronaut](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) |
| 04_grass.png | 271 × 271 | Grass 01. linolafett. Grayscale texture prepared by scikit-image. | [Original photograph](https://www.deviantart.com/linolafett/art/Grass-01-434853879), [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| 05_courtyard.png | 383 × 256 | IMG_2143. Daniel Büchele (danielbuechele), 2011. Source copy distributed as china.jpg in scikit-learn. | [Original photograph](https://www.flickr.com/photos/danielbuechele/6061409035/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| 06_deep_field.png | 349 × 304 | Hubble eXtreme Deep Field. NASA, ESA, G. Illingworth, D. Magee and P. Oesch (UC Santa Cruz), R. Bouwens (Leiden University) and the HUDF09 Team. | [NASA image and credits](https://science.nasa.gov/image-detail/hubble-xdf/), public domain per [scikit-image hubble_deep_field](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.hubble_deep_field) |
| 07_coins.png | 368 × 290 | Greek coins from Pompeii. Brooklyn Museum collection. | [Brooklyn Museum source](https://www.brooklynmuseum.org/opencollection/archives/image/51611), no known copyright restrictions per [scikit-image coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins) |
| 08_color_field.png | 319 × 247 | Smooth RGB field for inspecting banding. | Original mathematical pattern for this assignment |
| 09_waveforms.png | 347 × 223 | Flat background, thin grid lines and curved color traces. | Original mathematical pattern for this assignment |
| 10_weave.png | 257 × 289 | Periodic weave with fine luminance variations. | Original mathematical pattern for this assignment |

The upstream files came from [scikit-image v0.21.0](https://github.com/scikit-image/scikit-image/tree/v0.21.0/skimage/data) and [scikit-learn 1.5.2](https://github.com/scikit-learn/scikit-learn/tree/1.5.2/sklearn/datasets/images). The included `public_SHA256SUMS.txt` records the exact course PNGs.
