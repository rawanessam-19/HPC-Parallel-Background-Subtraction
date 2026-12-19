#ifndef PREPROCESSING_H
#define PREPROCESSING_H

#include "ImageIO.h"

#include <vector>

std::vector<float> calculateMeanBackground(
    const std::vector<GrayImage>& frames,
    int M
);

GrayImage backgroundToImage(
    const std::vector<float>& background,
    int width,
    int height
);

#endif
