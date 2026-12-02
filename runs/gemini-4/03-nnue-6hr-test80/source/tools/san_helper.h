#pragma once

#include "../position.h"
#include "../movegen.h"
#include <string>
#include <cctype>

// Lightweight SAN parser using our own engine's legal MoveGen — strictly for reading
// opening move sequences from resources/fastchess/UHO.pgn (ignoring any external annotations).
inline Move parseSanMove(const Position& pos, const std::string& rawTok) {
    std::string s = rawTok;
    while (!s.empty() && (s.back() == '+' || s.back() == '#' || s.back() == '!' || s.back() == '?')) {
        s.pop_back();
    }
    if (s.empty()) return MOVE_NONE;

    MoveList list;
    MoveGen::generateAll(pos, list);

    if (s == "O-O" || s == "0-0") {
        for (Move m : list) {
            if (moveFlag(m) == MF_KCASTLE && pos.isLegal(m)) return m;
        }
        return MOVE_NONE;
    }
    if (s == "O-O-O" || s == "0-0-0") {
        for (Move m : list) {
            if (moveFlag(m) == MF_QCASTLE && pos.isLegal(m)) return m;
        }
        return MOVE_NONE;
    }

    PieceType promo = NO_PIECE_TYPE;
    size_t eq = s.find('=');
    if (eq != std::string::npos && eq + 1 < s.size()) {
        char pc = char(std::toupper(static_cast<unsigned char>(s[eq + 1])));
        if (pc == 'Q') promo = QUEEN;
        else if (pc == 'R') promo = ROOK;
        else if (pc == 'B') promo = BISHOP;
        else if (pc == 'N') promo = KNIGHT;
        s = s.substr(0, eq);
    }

    PieceType pt = PAWN;
    size_t idx = 0;
    if (!s.empty() && s[0] >= 'A' && s[0] <= 'Z') {
        switch (s[0]) {
            case 'N': pt = KNIGHT; break;
            case 'B': pt = BISHOP; break;
            case 'R': pt = ROOK; break;
            case 'Q': pt = QUEEN; break;
            case 'K': pt = KING; break;
            default: return MOVE_NONE;
        }
        idx = 1;
    }

    std::string rest;
    for (size_t i = idx; i < s.size(); ++i) {
        if (s[i] != 'x') rest += s[i];
    }
    if (rest.size() < 2) return MOVE_NONE;

    char tf = rest[rest.size() - 2];
    char tr = rest[rest.size() - 1];
    if (tf < 'a' || tf > 'h' || tr < '1' || tr > '8') return MOVE_NONE;
    int toSq = makeSquare(tf - 'a', tr - '1');

    int disFile = -1, disRank = -1;
    for (size_t i = 0; i + 2 < rest.size(); ++i) {
        if (rest[i] >= 'a' && rest[i] <= 'h') disFile = rest[i] - 'a';
        else if (rest[i] >= '1' && rest[i] <= '8') disRank = rest[i] - '1';
    }

    for (Move m : list) {
        if (moveTo(m) != toSq) continue;
        int from = moveFrom(m);
        if (pieceType(pos.board[from]) != pt) continue;
        if (disFile != -1 && fileOf(from) != disFile) continue;
        if (disRank != -1 && rankOf(from) != disRank) continue;
        if (promo != NO_PIECE_TYPE) {
            if (!isPromotion(m) || promoPiece(m) != promo) continue;
        } else if (isPromotion(m)) {
            continue;
        }
        if (pos.isLegal(m)) return m;
    }
    return MOVE_NONE;
}
