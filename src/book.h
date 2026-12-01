// book.h
#pragma once
#include "position.h"
#include <cstdint>
#include <string>

// Księga otwarć w formacie Polyglot ("book.bin").
namespace Book {
    // Wczytuje książkę. Zwraca false, gdy pliku nie ma albo nie jest to
    // poprawna książka Polyglot (np. wskaźnik Git LFS zamiast danych).
    bool load(const std::string& filename);

    bool is_loaded();
    const std::string& loaded_file();

    // Stan książki w jednej linii, np. "book.bin loaded (12345 positions)".
    std::string status();

    // Czy silnik ma korzystać z książki (opcja UCI "OwnBook").
    void set_enabled(bool enabled);
    bool enabled();

    // Klucz Zobrista w standardzie Polyglot.
    uint64_t key(const Position& pos);

    // Losowy (ważony) ruch z książki dla pozycji albo MOVE_NONE.
    Move probe(const Position& pos);
}
