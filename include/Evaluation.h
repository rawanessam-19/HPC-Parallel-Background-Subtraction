#ifndef EVALUATION_H
#define EVALUATION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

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

std::vector<std::string> listMaskFiles(const std::string& folder);

MaskComparison compareMaskFolders(
    const std::string& referenceFolder,
    const std::string& testFolder
);

bool backgroundsIdentical(
    const std::vector<float>& a,
    const std::vector<float>& b
);

#endif
