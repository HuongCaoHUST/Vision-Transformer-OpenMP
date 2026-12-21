#ifndef CIFAR10_PREPROCESS_HPP
#define CIFAR10_PREPROCESS_HPP

/*
 * CIFAR-10 per-channel statistics, in RGB order, matching torchvision's
 * transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
 *                       std =(0.2470, 0.2435, 0.2616)).
 *
 * Preprocessing pipeline: pixel [0, 255] -> / 255 -> [0, 1]
 *                         -> (x - mean[channel]) / std[channel].
 * Output channel order is RGB (channel 0 = R, 1 = G, 2 = B), matching the
 * PyTorch reference (PIL/ToTensor produce RGB).
 */
inline constexpr float kCifar10MeanRgb[3] = {0.4914f, 0.4822f, 0.4465f};
inline constexpr float kCifar10StdRgb[3] = {0.2470f, 0.2435f, 0.2616f};

/*
 * cv::imread(..., cv::IMREAD_COLOR) returns pixels in BGR order.  Map each
 * output RGB channel to the OpenCV channel that holds it: R <- 2, G <- 1,
 * B <- 0.
 */
inline constexpr int kCifar10RgbToBgr[3] = {2, 1, 0};

/*
 * Normalize one RGB output channel from an OpenCV BGR pixel.
 * `bgr` points to the three channels in OpenCV order (B, G, R);
 * `rgb_channel` is 0, 1, 2 for R, G, B.
 */
static inline float cifar10_normalize_rgb_channel(const unsigned char bgr[3],
                                                  int rgb_channel)
{
    const unsigned char value = bgr[kCifar10RgbToBgr[rgb_channel]];
    return (static_cast<float>(value) / 255.0f - kCifar10MeanRgb[rgb_channel])
        / kCifar10StdRgb[rgb_channel];
}

#endif /* CIFAR10_PREPROCESS_HPP */
