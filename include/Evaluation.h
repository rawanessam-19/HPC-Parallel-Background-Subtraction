#ifndef EVALUATION_H
#define EVALUATION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Result of comparing two folders of *_mask.png files pixel by pixel.
struct MaskComparison
{
    std::size_t comparedMasks = 0;
    std::uint64_t comparedPixels = 0;
    std::uint64_t mismatchedPixels = 0;
    bool filenamesMatch = true;
    bool dimensionsMatch = true;

    bool matches() const
    {
        return filenamesMatch && dimensionsMatch &&
               mismatchedPixels == 0 && comparedMasks > 0;
    }
};

// Sorted paths of the *_mask.png files in a folder (empty if it is missing).
std::vector<std::string> listMaskFiles(const std::string& folder);

// Compare two mask folders file by file and pixel by pixel.
MaskComparison compareMaskFolders(
    const std::string& referenceFolder,
    const std::string& testFolder
);

// Bit-exact comparison of two background models.
bool backgroundsIdentical(
    const std::vector<float>& a,
    const std::vector<float>& b
);

#endif
