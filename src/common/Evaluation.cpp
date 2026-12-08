#include "Evaluation.h"
#include "ImageIO.h"

#include <algorithm>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

std::vector<std::string> listMaskFiles(const std::string& folder)
{
    std::vector<std::string> files;

    if (!fs::exists(folder))
        return files;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
            continue;

        const std::string extension = entry.path().extension().string();
        const std::string stem = entry.path().stem().string();

        if (extension == ".png" && stem.size() >= 5 &&
            stem.compare(stem.size() - 5, 5, "_mask") == 0)
        {
            files.push_back(entry.path().string());
        }
    }

    std::sort(files.begin(), files.end());
    return files;
}


MaskComparison compareMaskFolders(
    const std::string& referenceFolder,
    const std::string& testFolder)
{
    MaskComparison result;

    const std::vector<std::string> reference = listMaskFiles(referenceFolder);
    const std::vector<std::string> test = listMaskFiles(testFolder);

    if (reference.size() != test.size())
    {
        result.filenamesMatch = false;
        return result;
    }

    for (std::size_t i = 0; i < reference.size(); ++i)
    {
        if (fs::path(reference[i]).filename() != fs::path(test[i]).filename())
        {
            result.filenamesMatch = false;
            continue;
        }

        // Image decoding stays in ImageIO; the comparison itself is manual.
        const GrayImage a = loadImage(reference[i]);
        const GrayImage b = loadImage(test[i]);

        if (a.width != b.width || a.height != b.height)
        {
            result.dimensionsMatch = false;
            continue;
        }

        ++result.comparedMasks;
        result.comparedPixels += a.pixels.size();

        for (std::size_t p = 0; p < a.pixels.size(); ++p)
        {
            if (a.pixels[p] != b.pixels[p])
                ++result.mismatchedPixels;
        }
    }

    return result;
}


bool backgroundsIdentical(
    const std::vector<float>& a,
    const std::vector<float>& b)
{
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
