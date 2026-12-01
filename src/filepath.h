// filepath.h
#pragma once
#include <fstream>
#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

// Wyszukiwanie plików danych (sieć NNUE, książka otwarć) obok binarki.
namespace FilePath {
    inline bool readable(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        return file.good();
    }

    inline std::string executable_directory() {
#ifdef _WIN32
        char buffer[MAX_PATH];
        const DWORD length = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
        if (length == 0 || length == MAX_PATH)
            return {};
        const std::string path(buffer, length);
#else
        char buffer[4096];
        const ssize_t length = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
        if (length <= 0)
            return {};
        const std::string path(buffer, static_cast<std::size_t>(length));
#endif
        const auto slash = path.find_last_of("/\\");
        return slash == std::string::npos ? std::string{} : path.substr(0, slash);
    }

    // Kolejno: podana ścieżka, katalog "data", katalog binarki, "data" przy binarce.
    inline std::string resolve(const std::string& name) {
        if (name.empty() || readable(name))
            return name;
        const std::string directory = executable_directory();
        const std::string candidates[] = {
            "data/" + name,
            directory + "/" + name,
            directory + "/data/" + name,
        };
        for (const std::string& candidate : candidates)
            if (readable(candidate))
                return candidate;
        return name;
    }
}
