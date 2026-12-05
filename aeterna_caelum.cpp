// Aeterna Caelum v0.3 — Single-File Edition (Android OEX / Chessis Ready)
// Pure Handcrafted Evaluation (HCE) UCI chess engine without NNUE.
// Features: Magic Bitboards, 4-Way Lockless TT, Lazy SMP (1-8 threads),
//           Staged Move Generation, SEE, Pawn Hash Table, Tapered HCE with
//           King Safety, Outposts, Threats & Endgame Mop-up/Scaling,
//           PVS, Aspiration Windows, NMP, RFP, Razoring, Futility, LMP, LMR,
//           IIR, Killers, Countermoves, Capture & Continuation History,
//           MultiPV, Clear Hash, Dynamic Time Management.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace caelum {

// ============================================================================
// 1. Core Types & Portable Bit Intrinsics (ARM64 + x86_64)
// ============================================================================

using U64 = uint64_t;
using U32 = uint32_t;
using U16 = uint16_t;
using U8  = uint8_t;

constexpr const char* ENGINE_NAME    = "Aeterna Caelum";
constexpr const char* ENGINE_VERSION = "0.3";
constexpr const char* ENGINE_AUTHOR  = "Aeterna";

constexpr int MAX_PLY         = 128;
constexpr int MAX_MOVES       = 256;
constexpr int INF_SCORE       = 32000;
constexpr int EVAL_NONE       = 32001;
constexpr int MATE_SCORE      = 31000;
constexpr int MATE_IN_MAX_PLY = MATE_SCORE - MAX_PLY;
constexpr int MAX_THREADS     = 8;
constexpr int MAX_MULTIPV     = 32;

static std::mutex io_mutex;

enum Color : int { WHITE = 0, BLACK = 1, COLOR_NB = 2 };
inline constexpr Color operator~(Color c) { return static_cast<Color>(c ^ 1); }

enum PieceType : int {
    PT_NONE = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6,
    PIECE_TYPE_NB = 7
};

enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_ROOK = 4, W_QUEEN = 5, W_KING = 6,
    B_PAWN = 9, B_KNIGHT = 10, B_BISHOP = 11, B_ROOK = 12, B_QUEEN = 13, B_KING = 14,
    PIECE_NB = 16
};

inline constexpr Piece make_piece(Color c, PieceType pt) { return static_cast<Piece>((c << 3) | pt); }
inline constexpr PieceType type_of(Piece p) { return static_cast<PieceType>(p & 7); }
inline constexpr Color color_of(Piece p) { return static_cast<Color>((p >> 3) & 1); }
inline constexpr int piece_idx(Piece p) { return color_of(p) * 6 + (type_of(p) - 1); } // 0..11

enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64
};

inline constexpr int file_of(int sq) { return sq & 7; }
inline constexpr int rank_of(int sq) { return sq >> 3; }
inline constexpr int make_sq(int f, int r) { return (r << 3) | f; }
inline constexpr int flip_sq(int sq) { return sq ^ 56; }
inline int chebyshev_dist(int s1, int s2) {
    return std::max(std::abs(file_of(s1) - file_of(s2)), std::abs(rank_of(s1) - rank_of(s2)));
}
inline int manhattan_dist(int s1, int s2) {
    return std::abs(file_of(s1) - file_of(s2)) + std::abs(rank_of(s1) - rank_of(s2));
}

enum CastlingRight : U8 {
    CASTLE_NONE = 0, CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8, CASTLE_ALL = 15
};

enum MoveFlag : U16 {
    FLAG_QUIET = 0, FLAG_DOUBLE_PUSH = 1, FLAG_KING_CASTLE = 2, FLAG_QUEEN_CASTLE = 3,
    FLAG_CAPTURE = 4, FLAG_EP_CAPTURE = 5,
    FLAG_PROMO_N = 8, FLAG_PROMO_B = 9, FLAG_PROMO_R = 10, FLAG_PROMO_Q = 11,
    FLAG_PROMO_CAP_N = 12, FLAG_PROMO_CAP_B = 13, FLAG_PROMO_CAP_R = 14, FLAG_PROMO_CAP_Q = 15
};

using Move = U16;
constexpr Move MOVE_NONE = 0;

inline constexpr Move make_move(int from, int to, MoveFlag flag = FLAG_QUIET) {
    return static_cast<Move>((from & 63) | ((to & 63) << 6) | ((flag & 15) << 12));
}
inline constexpr int move_from(Move m) { return m & 63; }
inline constexpr int move_to(Move m) { return (m >> 6) & 63; }
inline constexpr MoveFlag move_flag(Move m) { return static_cast<MoveFlag>((m >> 12) & 15); }
inline constexpr bool move_is_capture(Move m) { return (m & (4 << 12)) != 0; }
inline constexpr bool move_is_promo(Move m) { return (m & (8 << 12)) != 0; }
inline constexpr bool move_is_ep(Move m) { return move_flag(m) == FLAG_EP_CAPTURE; }
inline constexpr PieceType move_promo_type(Move m) { return static_cast<PieceType>(KNIGHT + ((m >> 12) & 3)); }

inline std::string square_to_str(int sq) {
    std::string s(2, ' ');
    s[0] = static_cast<char>('a' + file_of(sq));
    s[1] = static_cast<char>('1' + rank_of(sq));
    return s;
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s = square_to_str(move_from(m)) + square_to_str(move_to(m));
    if (move_is_promo(m)) {
        static constexpr char promo_chars[] = {'n', 'b', 'r', 'q'};
        s += promo_chars[(m >> 12) & 3];
    }
    return s;
}

inline int popcount(U64 bb) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(bb);
#else
    int c = 0; while (bb) { bb &= bb - 1; ++c; } return c;
#endif
}

inline int lsb(U64 bb) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bb);
#else
    int i = 0; while ((bb & 1ULL) == 0) { bb >>= 1; ++i; } return i;
#endif
}

inline int pop_lsb(U64& bb) {
    int sq = lsb(bb);
    bb &= bb - 1;
    return sq;
}

// ============================================================================
// 2. Bitboards & Fancy Magic Bitboards (Zero-Latency Startup)
// ============================================================================

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_H = FILE_A << 7;
constexpr U64 RANK_1 = 0x00000000000000FFULL;
constexpr U64 RANK_2 = RANK_1 << 8;
constexpr U64 RANK_3 = RANK_1 << 16;
constexpr U64 RANK_6 = RANK_1 << 40;
constexpr U64 RANK_7 = RANK_1 << 48;
constexpr U64 RANK_8 = RANK_1 << 56;
constexpr U64 LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;
constexpr U64 DARK_SQUARES  = 0xAA55AA55AA55AA55ULL;

static U64 PAWN_ATTACKS[2][64];
static U64 KNIGHT_ATTACKS[64];
static U64 KING_ATTACKS[64];
static U64 PASSED_MASKS[2][64];
static U64 OUTPOST_MASKS[2][64];
static U64 ADJACENT_FILES[8];
static U64 FORWARD_RANKS[2][8];

static U64 ROOK_MASKS[64];
static U64 BISHOP_MASKS[64];
static int ROOK_SHIFTS[64];
static int BISHOP_SHIFTS[64];
static U64* ROOK_PTR[64];
static U64* BISHOP_PTR[64];
static U64 ROOK_TABLE[102400];
static U64 BISHOP_TABLE[5248];

static constexpr U64 ROOK_MAGICS[64] = {
    0x0180008028D34000ULL, 0x2040002000100044ULL, 0x0200208200400810ULL, 0x7100080500201001ULL,
    0x0A00200810020004ULL, 0x8100080204000100ULL, 0x3580008022000100ULL, 0x008006450004A080ULL,
    0x00C0800020400090ULL, 0x9000401000402002ULL, 0x0160801000200080ULL, 0x0003001001002008ULL,
    0x0000800400080080ULL, 0x0000800400800200ULL, 0x2141010002000401ULL, 0x120500044600A900ULL,
    0x0000208000804000ULL, 0x0000808020004013ULL, 0x00A0008020100080ULL, 0x00B0004008004400ULL,
    0x4006020008211084ULL, 0x3000808004000200ULL, 0x40A0040090084102ULL, 0x0420020014806504ULL,
    0x8000400580017080ULL, 0x4040200080400080ULL, 0x1400100480200480ULL, 0x0005220200108940ULL,
    0x0023000500080010ULL, 0x800A008080020400ULL, 0x0401002100020084ULL, 0x1004210200144484ULL,
    0x0800400028800082ULL, 0x021A200641401001ULL, 0x084280A003801000ULL, 0x0200100101002008ULL,
    0x9001000801001004ULL, 0x1001002803000400ULL, 0x0104100104000208ULL, 0x8000008842001914ULL,
    0x8000800040008020ULL, 0x1A30144020004008ULL, 0x0010002804002000ULL, 0x1008001000808008ULL,
    0x2029001008010004ULL, 0x0002000409020010ULL, 0x0090420108040010ULL, 0x0058810080420004ULL,
    0x0420402102008200ULL, 0x0010004000200840ULL, 0x8011408020120600ULL, 0x7800480010008280ULL,
    0x2248000C004200C0ULL, 0x0002000811040200ULL, 0x000008100A990400ULL, 0x1000240900964200ULL,
    0x8880470010208001ULL, 0x0001001200802042ULL, 0x4004200010084101ULL, 0x0400200409001001ULL,
    0x0622010490200802ULL, 0x140100084204006DULL, 0x0028080090010204ULL, 0x1022044100803402ULL
};

static constexpr U64 BISHOP_MAGICS[64] = {
    0x401020280244C448ULL, 0x04024801010E0010ULL, 0x0021012400804100ULL, 0x00281A01A0280280ULL,
    0x0184042020000100ULL, 0x04064120202A4400ULL, 0x0020840402400002ULL, 0x6104802802100404ULL,
    0x002040080200C200ULL, 0x0020106401006201ULL, 0x0004490604010000ULL, 0x0E01482084200100ULL,
    0x4140060A10020080ULL, 0x0000482804100000ULL, 0x04000200900411C2ULL, 0x8829310888010800ULL,
    0x0022001020025080ULL, 0x081004040400D400ULL, 0x000401080E240010ULL, 0x3004000806A8A411ULL,
    0x0004050201210180ULL, 0x0202000090442024ULL, 0x180A108080B02808ULL, 0x00030000240202A1ULL,
    0x1130070108081009ULL, 0x0002500082440809ULL, 0x402A010042240400ULL, 0x8884004008081100ULL,
    0xD100840204802000ULL, 0x0008004002005E00ULL, 0x2040810002011000ULL, 0x8004030008212702ULL,
    0x8008603002182A00ULL, 0x0012101000030200ULL, 0x8704403000020400ULL, 0x0020400820120200ULL,
    0x8024010400020082ULL, 0x0120004082410091ULL, 0x0010008220008200ULL, 0x000829002A084208ULL,
    0x0018080884408800ULL, 0x0184008888400420ULL, 0x04010C03C8000400ULL, 0x4440414208000082ULL,
    0x200040010A00A101ULL, 0x0008100081A00204ULL, 0x8052161222004C18ULL, 0x0002044048800A00ULL,
    0x000400840521090CULL, 0x0600C60205200002ULL, 0x00105100809000A0ULL, 0x00B0004084110000ULL,
    0x2000001002021800ULL, 0x0102040408021004ULL, 0x2788A05414005800ULL, 0x0020380881004055ULL,
    0xB406020080880908ULL, 0x0001090108020208ULL, 0x000508A103A0B000ULL, 0x0103E00041208840ULL,
    0x0802002146208200ULL, 0x4890481072900101ULL, 0x0023104410244044ULL, 0x0220049420434200ULL
};

inline U64 bb_of(int sq) { return 1ULL << sq; }

static U64 calc_rook_attacks_slow(int sq, U64 occ) {
    U64 res = 0ULL;
    int r = rank_of(sq), f = file_of(sq);
    for (int rr = r + 1; rr <= 7; ++rr) { U64 b = bb_of(make_sq(f, rr)); res |= b; if (occ & b) break; }
    for (int rr = r - 1; rr >= 0; --rr) { U64 b = bb_of(make_sq(f, rr)); res |= b; if (occ & b) break; }
    for (int ff = f + 1; ff <= 7; ++ff) { U64 b = bb_of(make_sq(ff, r)); res |= b; if (occ & b) break; }
    for (int ff = f - 1; ff >= 0; --ff) { U64 b = bb_of(make_sq(ff, r)); res |= b; if (occ & b) break; }
    return res;
}

static U64 calc_bishop_attacks_slow(int sq, U64 occ) {
    U64 res = 0ULL;
    int r = rank_of(sq), f = file_of(sq);
    for (int rr = r + 1, ff = f + 1; rr <= 7 && ff <= 7; ++rr, ++ff) { U64 b = bb_of(make_sq(ff, rr)); res |= b; if (occ & b) break; }
    for (int rr = r + 1, ff = f - 1; rr <= 7 && ff >= 0; ++rr, --ff) { U64 b = bb_of(make_sq(ff, rr)); res |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f + 1; rr >= 0 && ff <= 7; --rr, ++ff) { U64 b = bb_of(make_sq(ff, rr)); res |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; --rr, --ff) { U64 b = bb_of(make_sq(ff, rr)); res |= b; if (occ & b) break; }
    return res;
}

static void init_bitboards() {
    for (int f = 0; f < 8; ++f) {
        U64 m = 0ULL;
        if (f > 0) m |= FILE_A << (f - 1);
        if (f < 7) m |= FILE_A << (f + 1);
        ADJACENT_FILES[f] = m;
    }

    for (int r = 0; r < 8; ++r) {
        U64 wa = 0ULL, ba = 0ULL;
        for (int rr = r + 1; rr < 8; ++rr) wa |= RANK_1 << (rr * 8);
        for (int rr = r - 1; rr >= 0; --rr) ba |= RANK_1 << (rr * 8);
        FORWARD_RANKS[WHITE][r] = wa;
        FORWARD_RANKS[BLACK][r] = ba;
    }

    U64* r_cur = ROOK_TABLE;
    U64* b_cur = BISHOP_TABLE;

    for (int sq = 0; sq < 64; ++sq) {
        U64 bb = bb_of(sq);
        int r = rank_of(sq), f = file_of(sq);

        PAWN_ATTACKS[WHITE][sq] = ((bb & ~FILE_A) << 7) | ((bb & ~FILE_H) << 9);
        PAWN_ATTACKS[BLACK][sq] = ((bb & ~FILE_H) >> 7) | ((bb & ~FILE_A) >> 9);

        static constexpr int kdr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int kdf[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        U64 kn = 0ULL;
        for (int i = 0; i < 8; ++i) {
            int nr = r + kdr[i], nf = f + kdf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= bb_of(make_sq(nf, nr));
        }
        KNIGHT_ATTACKS[sq] = kn;

        U64 kg = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kg |= bb_of(make_sq(nf, nr));
            }
        }
        KING_ATTACKS[sq] = kg;

        U64 fm = FILE_A << f;
        PASSED_MASKS[WHITE][sq]  = (fm | ADJACENT_FILES[f]) & FORWARD_RANKS[WHITE][r];
        PASSED_MASKS[BLACK][sq]  = (fm | ADJACENT_FILES[f]) & FORWARD_RANKS[BLACK][r];
        OUTPOST_MASKS[WHITE][sq] = ADJACENT_FILES[f] & FORWARD_RANKS[WHITE][r];
        OUTPOST_MASKS[BLACK][sq] = ADJACENT_FILES[f] & FORWARD_RANKS[BLACK][r];

        // Rook magic table
        U64 rmask = 0ULL;
        for (int rr = r + 1; rr <= 6; ++rr) rmask |= bb_of(make_sq(f, rr));
        for (int rr = r - 1; rr >= 1; --rr) rmask |= bb_of(make_sq(f, rr));
        for (int ff = f + 1; ff <= 6; ++ff) rmask |= bb_of(make_sq(ff, r));
        for (int ff = f - 1; ff >= 1; --ff) rmask |= bb_of(make_sq(ff, r));
        ROOK_MASKS[sq]  = rmask;
        ROOK_SHIFTS[sq] = 64 - popcount(rmask);
        ROOK_PTR[sq]    = r_cur;
        U64 sub = 0ULL;
        do {
            size_t idx = static_cast<size_t>((sub * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq]);
            r_cur[idx] = calc_rook_attacks_slow(sq, sub);
            sub = (sub - rmask) & rmask;
        } while (sub);
        r_cur += (1ULL << popcount(rmask));

        // Bishop magic table
        U64 bmask = 0ULL;
        for (int rr = r + 1, ff = f + 1; rr <= 6 && ff <= 6; ++rr, ++ff) bmask |= bb_of(make_sq(ff, rr));
        for (int rr = r + 1, ff = f - 1; rr <= 6 && ff >= 1; ++rr, --ff) bmask |= bb_of(make_sq(ff, rr));
        for (int rr = r - 1, ff = f + 1; rr >= 1 && ff <= 6; --rr, ++ff) bmask |= bb_of(make_sq(ff, rr));
        for (int rr = r - 1, ff = f - 1; rr >= 1 && ff >= 1; --rr, --ff) bmask |= bb_of(make_sq(ff, rr));
        BISHOP_MASKS[sq]  = bmask;
        BISHOP_SHIFTS[sq] = 64 - popcount(bmask);
        BISHOP_PTR[sq]    = b_cur;
        sub = 0ULL;
        do {
            size_t idx = static_cast<size_t>((sub * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq]);
            b_cur[idx] = calc_bishop_attacks_slow(sq, sub);
            sub = (sub - bmask) & bmask;
        } while (sub);
        b_cur += (1ULL << popcount(bmask));
    }
}

inline U64 rook_attacks(int sq, U64 occ) {
    return ROOK_PTR[sq][((occ & ROOK_MASKS[sq]) * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq]];
}

inline U64 bishop_attacks(int sq, U64 occ) {
    return BISHOP_PTR[sq][((occ & BISHOP_MASKS[sq]) * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq]];
}

inline U64 queen_attacks(int sq, U64 occ) {
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
}

// ============================================================================
// 3. Zobrist Hashing (Full + Incremental Pawn Key)
// ============================================================================

namespace zobrist {

static U64 PIECE_SQ[PIECE_NB][64];
static U64 SIDE;
static U64 CASTLING[16];
static U64 EP_FILE[8];

static U64 splitmix64(U64& state) {
    U64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init() {
    U64 seed = 0x5A17C4E10F9B2D31ULL;
    for (int p = 0; p < PIECE_NB; ++p)
        for (int sq = 0; sq < 64; ++sq)
            PIECE_SQ[p][sq] = splitmix64(seed);
    SIDE = splitmix64(seed);
    for (int i = 0; i < 16; ++i) CASTLING[i] = splitmix64(seed);
    for (int f = 0; f < 8; ++f)  EP_FILE[f]  = splitmix64(seed);
}

} // namespace zobrist

// ============================================================================
// 4. Board Representation
// ============================================================================

constexpr const char* STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static constexpr U8 CASTLE_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

struct UndoInfo {
    Piece captured = NO_PIECE;
    U8 castling = CASTLE_NONE;
    int ep_sq = SQ_NONE;
    int halfmove = 0;
    int ply_from_null = 0;
    U64 hash = 0ULL;
    U64 pawn_hash = 0ULL;
};

class Board {
public:
    Board() { history.reserve(512); set_fen(STARTPOS_FEN); }

    bool set_fen(const std::string& fen) {
        clear();
        std::istringstream iss(fen);
        std::string placement, stm, cast, ep;
        if (!(iss >> placement)) {
            set_fen_unchecked(STARTPOS_FEN);
            return false;
        }
        iss >> stm >> cast >> ep;

        int rank = 7, file = 0;
        for (char ch : placement) {
            if (ch == '/') { --rank; file = 0; }
            else if (std::isdigit(static_cast<unsigned char>(ch))) { file += ch - '0'; }
            else {
                Color c = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
                char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                PieceType pt = PT_NONE;
                switch (lc) {
                    case 'p': pt = PAWN; break;
                    case 'n': pt = KNIGHT; break;
                    case 'b': pt = BISHOP; break;
                    case 'r': pt = ROOK; break;
                    case 'q': pt = QUEEN; break;
                    case 'k': pt = KING; break;
                    default: break;
                }
                if (pt != PT_NONE && rank >= 0 && rank < 8 && file >= 0 && file < 8)
                    put_piece(make_piece(c, pt), make_sq(file, rank));
                ++file;
            }
        }

        // Guard against malformed FENs missing either king (prevents lsb(0) UB)
        if (popcount(pieces(WHITE, KING)) != 1 || popcount(pieces(BLACK, KING)) != 1) {
            set_fen_unchecked(STARTPOS_FEN);
            return false;
        }

        side = (stm == "b") ? BLACK : WHITE;
        if (side == BLACK) hash ^= zobrist::SIDE;

        for (char ch : cast) {
            if (ch == 'K') castling |= CASTLE_WK;
            else if (ch == 'Q') castling |= CASTLE_WQ;
            else if (ch == 'k') castling |= CASTLE_BK;
            else if (ch == 'q') castling |= CASTLE_BQ;
        }
        hash ^= zobrist::CASTLING[castling];

        // Only hash/set EP square when an enemy pawn can actually attack it
        if (ep != "-" && ep.size() == 2) {
            int ef = ep[0] - 'a', er = ep[1] - '1';
            if (ef >= 0 && ef < 8 && er >= 0 && er < 8) {
                int cand = make_sq(ef, er);
                if (PAWN_ATTACKS[~side][cand] & pieces(side, PAWN)) {
                    ep_sq = cand;
                    hash ^= zobrist::EP_FILE[ef];
                }
            }
        }

        if (!(iss >> halfmove) || halfmove < 0) halfmove = 0;
        if (!(iss >> fullmove) || fullmove < 1) fullmove = 1;
        ply_from_null = 0;
        return true;
    }

    std::string to_fen() const {
        std::ostringstream oss;
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                Piece p = mailbox[make_sq(f, r)];
                if (p == NO_PIECE) { ++empty; }
                else {
                    if (empty) { oss << empty; empty = 0; }
                    static constexpr char chars[] = " PNBRQK  pnbrqk ";
                    oss << chars[p];
                }
            }
            if (empty) oss << empty;
            if (r > 0) oss << '/';
        }
        oss << (side == WHITE ? " w " : " b ");
        if (castling == CASTLE_NONE) oss << '-';
        else {
            if (castling & CASTLE_WK) oss << 'K';
            if (castling & CASTLE_WQ) oss << 'Q';
            if (castling & CASTLE_BK) oss << 'k';
            if (castling & CASTLE_BQ) oss << 'q';
        }
        oss << ' ' << (ep_sq == SQ_NONE ? "-" : square_to_str(ep_sq))
            << ' ' << halfmove << ' ' << fullmove;
        return oss.str();
    }

    bool is_square_attacked(int sq, Color by) const {
        if (PAWN_ATTACKS[~by][sq] & pieces(by, PAWN)) return true;
        if (KNIGHT_ATTACKS[sq] & pieces(by, KNIGHT)) return true;
        if (KING_ATTACKS[sq] & pieces(by, KING)) return true;
        U64 occ = occupancy();
        U64 queens = pieces(by, QUEEN);
        if (bishop_attacks(sq, occ) & (pieces(by, BISHOP) | queens)) return true;
        if (rook_attacks(sq, occ) & (pieces(by, ROOK) | queens)) return true;
        return false;
    }

    U64 attackers_to(int sq, U64 occ) const {
        return (PAWN_ATTACKS[BLACK][sq] & pieces(WHITE, PAWN))
             | (PAWN_ATTACKS[WHITE][sq] & pieces(BLACK, PAWN))
             | (KNIGHT_ATTACKS[sq] & by_type[KNIGHT])
             | (KING_ATTACKS[sq] & by_type[KING])
             | (bishop_attacks(sq, occ) & (by_type[BISHOP] | by_type[QUEEN]))
             | (rook_attacks(sq, occ) & (by_type[ROOK] | by_type[QUEEN]));
    }

    bool in_check(Color c) const {
        U64 kbb = pieces(c, KING);
        return kbb && is_square_attacked(lsb(kbb), ~c);
    }
    bool in_check() const { return in_check(side); }

    bool make_move(Move m, UndoInfo& undo) {
        undo.castling      = castling;
        undo.ep_sq         = ep_sq;
        undo.halfmove      = halfmove;
        undo.ply_from_null = ply_from_null;
        undo.hash          = hash;
        undo.pawn_hash     = pawn_hash;
        undo.captured      = NO_PIECE;
        history.push_back(hash);

        int from = move_from(m), to = move_to(m);
        MoveFlag flag = move_flag(m);
        Color us = side, them = ~us;
        Piece moving = mailbox[from];

        if (ep_sq != SQ_NONE) {
            hash ^= zobrist::EP_FILE[file_of(ep_sq)];
            ep_sq = SQ_NONE;
        }

        ++halfmove;
        ++ply_from_null;
        if (type_of(moving) == PAWN) halfmove = 0;

        if (flag == FLAG_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            undo.captured = mailbox[cap_sq];
            remove_piece(cap_sq);
            halfmove = 0;
        } else if (move_is_capture(m)) {
            undo.captured = mailbox[to];
            remove_piece(to);
            halfmove = 0;
        }

        move_piece(from, to);

        if (flag == FLAG_DOUBLE_PUSH) {
            int cand_ep = (us == WHITE) ? (from + 8) : (from - 8);
            if (PAWN_ATTACKS[us][cand_ep] & pieces(them, PAWN)) {
                ep_sq = cand_ep;
                hash ^= zobrist::EP_FILE[file_of(ep_sq)];
            }
        } else if (flag == FLAG_KING_CASTLE) {
            if (us == WHITE) move_piece(SQ_H1, SQ_F1);
            else             move_piece(SQ_H8, SQ_F8);
        } else if (flag == FLAG_QUEEN_CASTLE) {
            if (us == WHITE) move_piece(SQ_A1, SQ_D1);
            else             move_piece(SQ_A8, SQ_D8);
        } else if (move_is_promo(m)) {
            remove_piece(to);
            put_piece(make_piece(us, move_promo_type(m)), to);
        }

        U8 new_castling = castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if (new_castling != castling) {
            hash ^= zobrist::CASTLING[castling] ^ zobrist::CASTLING[new_castling];
            castling = new_castling;
        }

        if (us == BLACK) ++fullmove;
        side = them;
        hash ^= zobrist::SIDE;

        if (in_check(us)) {
            unmake_move(m, undo);
            return false;
        }
        return true;
    }

    void unmake_move(Move m, const UndoInfo& undo) {
        history.pop_back();
        side = ~side;
        Color us = side;
        if (us == BLACK) --fullmove;

        int from = move_from(m), to = move_to(m);
        MoveFlag flag = move_flag(m);

        if (move_is_promo(m)) {
            remove_piece(to);
            put_piece(make_piece(us, PAWN), from);
        } else {
            move_piece(to, from);
        }

        if (flag == FLAG_KING_CASTLE) {
            if (us == WHITE) move_piece(SQ_F1, SQ_H1);
            else             move_piece(SQ_F8, SQ_H8);
        } else if (flag == FLAG_QUEEN_CASTLE) {
            if (us == WHITE) move_piece(SQ_D1, SQ_A1);
            else             move_piece(SQ_D8, SQ_A8);
        }

        if (flag == FLAG_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            put_piece(undo.captured, cap_sq);
        } else if (undo.captured != NO_PIECE) {
            put_piece(undo.captured, to);
        }

        castling      = undo.castling;
        ep_sq         = undo.ep_sq;
        halfmove      = undo.halfmove;
        ply_from_null = undo.ply_from_null;
        hash          = undo.hash;
        pawn_hash     = undo.pawn_hash;
    }

    void make_null_move(UndoInfo& undo) {
        undo.castling      = castling;
        undo.ep_sq         = ep_sq;
        undo.halfmove      = halfmove;
        undo.ply_from_null = ply_from_null;
        undo.hash          = hash;
        undo.pawn_hash     = pawn_hash;
        undo.captured      = NO_PIECE;
        history.push_back(hash);

        if (ep_sq != SQ_NONE) {
            hash ^= zobrist::EP_FILE[file_of(ep_sq)];
            ep_sq = SQ_NONE;
        }
        ++halfmove;
        ply_from_null = 0;
        side = ~side;
        hash ^= zobrist::SIDE;
    }

    void unmake_null_move(const UndoInfo& undo) {
        history.pop_back();
        side          = ~side;
        castling      = undo.castling;
        ep_sq         = undo.ep_sq;
        halfmove      = undo.halfmove;
        ply_from_null = undo.ply_from_null;
        hash          = undo.hash;
        pawn_hash     = undo.pawn_hash;
    }

    bool is_repetition() const {
        int n = static_cast<int>(history.size());
        int dist = std::min(halfmove, ply_from_null);
        int limit = std::max(0, n - dist);
        for (int i = n - 2; i >= limit; i -= 2)
            if (history[i] == hash) return true;
        return false;
    }

    bool is_draw_50() const { return halfmove >= 100; }

    bool is_insufficient_material() const {
        if (pieces(PAWN) | pieces(ROOK) | pieces(QUEEN)) return false;
        int minor = popcount(pieces(KNIGHT) | pieces(BISHOP));
        if (minor <= 1) return true;
        if (minor == 2 && popcount(pieces(WHITE, BISHOP)) == 1 && popcount(pieces(BLACK, BISHOP)) == 1) {
            int wb = lsb(pieces(WHITE, BISHOP)), bb = lsb(pieces(BLACK, BISHOP));
            if (((rank_of(wb) + file_of(wb)) & 1) == ((rank_of(bb) + file_of(bb)) & 1)) return true;
        }
        return false;
    }

    bool has_non_pawn_material(Color c) const {
        return (pieces(c, KNIGHT) | pieces(c, BISHOP) | pieces(c, ROOK) | pieces(c, QUEEN)) != 0ULL;
    }

    Piece piece_on(int sq) const { return mailbox[sq]; }
    U64 pieces(PieceType pt) const { return by_type[pt]; }
    U64 pieces(Color c) const { return by_color[c]; }
    U64 pieces(Color c, PieceType pt) const { return by_color[c] & by_type[pt]; }
    U64 occupancy() const { return by_color[WHITE] | by_color[BLACK]; }
    int king_sq(Color c) const {
        U64 kbb = pieces(c, KING);
        return kbb ? lsb(kbb) : (c == WHITE ? SQ_E1 : SQ_E8);
    }
    Color side_to_move() const { return side; }
    U8 castling_rights() const { return castling; }
    int ep_square() const { return ep_sq; }
    U64 hash_key() const { return hash; }
    U64 pawn_key() const { return pawn_hash; }

private:
    void set_fen_unchecked(const std::string& fen) {
        clear();
        std::istringstream iss(fen);
        std::string placement, stm, cast, ep;
        iss >> placement >> stm >> cast >> ep;
        int rank = 7, file = 0;
        for (char ch : placement) {
            if (ch == '/') { --rank; file = 0; }
            else if (std::isdigit(static_cast<unsigned char>(ch))) { file += ch - '0'; }
            else {
                Color c = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
                char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                PieceType pt = PT_NONE;
                switch (lc) {
                    case 'p': pt = PAWN; break; case 'n': pt = KNIGHT; break;
                    case 'b': pt = BISHOP; break; case 'r': pt = ROOK; break;
                    case 'q': pt = QUEEN; break; case 'k': pt = KING; break;
                    default: break;
                }
                if (pt != PT_NONE) put_piece(make_piece(c, pt), make_sq(file, rank));
                ++file;
            }
        }
        side = WHITE;
        castling = CASTLE_ALL;
        hash ^= zobrist::CASTLING[castling];
        halfmove = 0; fullmove = 1; ply_from_null = 0;
    }

    void clear() {
        for (int i = 0; i < PIECE_TYPE_NB; ++i) by_type[i] = 0ULL;
        for (int i = 0; i < COLOR_NB; ++i) by_color[i] = 0ULL;
        for (int i = 0; i < 64; ++i) mailbox[i] = NO_PIECE;
        side = WHITE; castling = CASTLE_NONE; ep_sq = SQ_NONE;
        halfmove = 0; fullmove = 1; ply_from_null = 0;
        hash = 0ULL; pawn_hash = 0ULL;
        history.clear();
    }
    void put_piece(Piece p, int sq) {
        U64 b = bb_of(sq);
        mailbox[sq] = p;
        by_type[type_of(p)] |= b;
        by_color[color_of(p)] |= b;
        hash ^= zobrist::PIECE_SQ[p][sq];
        if (type_of(p) == PAWN) pawn_hash ^= zobrist::PIECE_SQ[p][sq];
    }
    void remove_piece(int sq) {
        Piece p = mailbox[sq];
        U64 b = bb_of(sq);
        mailbox[sq] = NO_PIECE;
        by_type[type_of(p)] ^= b;
        by_color[color_of(p)] ^= b;
        hash ^= zobrist::PIECE_SQ[p][sq];
        if (type_of(p) == PAWN) pawn_hash ^= zobrist::PIECE_SQ[p][sq];
    }
    void move_piece(int from, int to) {
        Piece p = mailbox[from];
        U64 fb = bb_of(from) | bb_of(to);
        mailbox[from] = NO_PIECE;
        mailbox[to] = p;
        by_type[type_of(p)] ^= fb;
        by_color[color_of(p)] ^= fb;
        U64 delta = zobrist::PIECE_SQ[p][from] ^ zobrist::PIECE_SQ[p][to];
        hash ^= delta;
        if (type_of(p) == PAWN) pawn_hash ^= delta;
    }

    U64 by_type[PIECE_TYPE_NB];
    U64 by_color[COLOR_NB];
    Piece mailbox[64];
    Color side;
    U8 castling;
    int ep_sq;
    int halfmove;
    int fullmove;
    int ply_from_null;
    U64 hash;
    U64 pawn_hash;
    std::vector<U64> history;
};

// ============================================================================
// 5. Move Generation & Pseudo-Legal Verification
// ============================================================================

struct MoveList {
    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    int count = 0;
    inline void add(Move m) { moves[count++] = m; }
};

enum GenMode : int { GEN_ALL = 0, GEN_CAPTURES = 1, GEN_QUIETS = 2 };

static inline void add_promos(MoveList& list, int from, int to, bool is_cap) {
    if (is_cap) {
        list.add(make_move(from, to, FLAG_PROMO_CAP_Q));
        list.add(make_move(from, to, FLAG_PROMO_CAP_R));
        list.add(make_move(from, to, FLAG_PROMO_CAP_B));
        list.add(make_move(from, to, FLAG_PROMO_CAP_N));
    } else {
        list.add(make_move(from, to, FLAG_PROMO_Q));
        list.add(make_move(from, to, FLAG_PROMO_R));
        list.add(make_move(from, to, FLAG_PROMO_B));
        list.add(make_move(from, to, FLAG_PROMO_N));
    }
}

static void generate_moves(const Board& b, MoveList& list, GenMode mode = GEN_ALL) {
    list.count = 0;
    Color us = b.side_to_move(), them = ~us;
    U64 us_bb = b.pieces(us), them_bb = b.pieces(them), occ = us_bb | them_bb, empty = ~occ;
    bool gen_caps   = (mode != GEN_QUIETS);
    bool gen_quiets = (mode != GEN_CAPTURES);

    U64 pawns = b.pieces(us, PAWN);
    if (us == WHITE) {
        U64 push1 = (pawns << 8) & empty;
        if (gen_caps) {
            U64 push_promo = push1 & RANK_8;
            while (push_promo) {
                int to = pop_lsb(push_promo);
                if (mode == GEN_CAPTURES) list.add(make_move(to - 8, to, FLAG_PROMO_Q));
                else add_promos(list, to - 8, to, false);
            }
            U64 cap_l = ((pawns & ~FILE_A) << 7) & them_bb;
            U64 cap_r = ((pawns & ~FILE_H) << 9) & them_bb;
            while (cap_l) { int to = pop_lsb(cap_l); if (rank_of(to) == 7) add_promos(list, to - 7, to, true); else list.add(make_move(to - 7, to, FLAG_CAPTURE)); }
            while (cap_r) { int to = pop_lsb(cap_r); if (rank_of(to) == 7) add_promos(list, to - 9, to, true); else list.add(make_move(to - 9, to, FLAG_CAPTURE)); }
            int ep = b.ep_square();
            if (ep != SQ_NONE) {
                U64 ep_att = PAWN_ATTACKS[BLACK][ep] & pawns;
                while (ep_att) list.add(make_move(pop_lsb(ep_att), ep, FLAG_EP_CAPTURE));
            }
        }
        if (gen_quiets) {
            U64 push_quiet = push1 & ~RANK_8;
            while (push_quiet) { int to = pop_lsb(push_quiet); list.add(make_move(to - 8, to, FLAG_QUIET)); }
            U64 push2 = ((push1 & RANK_3) << 8) & empty;
            while (push2) { int to = pop_lsb(push2); list.add(make_move(to - 16, to, FLAG_DOUBLE_PUSH)); }
            if (mode == GEN_QUIETS) {
                // Underpromotions on quiet pushes (queen promo already tried in GEN_CAPTURES)
                U64 push_promo = push1 & RANK_8;
                while (push_promo) {
                    int to = pop_lsb(push_promo);
                    list.add(make_move(to - 8, to, FLAG_PROMO_R));
                    list.add(make_move(to - 8, to, FLAG_PROMO_B));
                    list.add(make_move(to - 8, to, FLAG_PROMO_N));
                }
            }
        }
    } else {
        U64 push1 = (pawns >> 8) & empty;
        if (gen_caps) {
            U64 push_promo = push1 & RANK_1;
            while (push_promo) {
                int to = pop_lsb(push_promo);
                if (mode == GEN_CAPTURES) list.add(make_move(to + 8, to, FLAG_PROMO_Q));
                else add_promos(list, to + 8, to, false);
            }
            U64 cap_l = ((pawns & ~FILE_H) >> 7) & them_bb;
            U64 cap_r = ((pawns & ~FILE_A) >> 9) & them_bb;
            while (cap_l) { int to = pop_lsb(cap_l); if (rank_of(to) == 0) add_promos(list, to + 7, to, true); else list.add(make_move(to + 7, to, FLAG_CAPTURE)); }
            while (cap_r) { int to = pop_lsb(cap_r); if (rank_of(to) == 0) add_promos(list, to + 9, to, true); else list.add(make_move(to + 9, to, FLAG_CAPTURE)); }
            int ep = b.ep_square();
            if (ep != SQ_NONE) {
                U64 ep_att = PAWN_ATTACKS[WHITE][ep] & pawns;
                while (ep_att) list.add(make_move(pop_lsb(ep_att), ep, FLAG_EP_CAPTURE));
            }
        }
        if (gen_quiets) {
            U64 push_quiet = push1 & ~RANK_1;
            while (push_quiet) { int to = pop_lsb(push_quiet); list.add(make_move(to + 8, to, FLAG_QUIET)); }
            U64 push2 = ((push1 & RANK_6) >> 8) & empty;
            while (push2) { int to = pop_lsb(push2); list.add(make_move(to + 16, to, FLAG_DOUBLE_PUSH)); }
            if (mode == GEN_QUIETS) {
                U64 push_promo = push1 & RANK_1;
                while (push_promo) {
                    int to = pop_lsb(push_promo);
                    list.add(make_move(to + 8, to, FLAG_PROMO_R));
                    list.add(make_move(to + 8, to, FLAG_PROMO_B));
                    list.add(make_move(to + 8, to, FLAG_PROMO_N));
                }
            }
        }
    }

    U64 target_mask = (mode == GEN_CAPTURES) ? them_bb : (mode == GEN_QUIETS ? empty : ~us_bb);

    U64 bb = b.pieces(us, KNIGHT);
    while (bb) {
        int from = pop_lsb(bb);
        U64 att = KNIGHT_ATTACKS[from] & target_mask;
        while (att) { int to = pop_lsb(att); list.add(make_move(from, to, (them_bb & bb_of(to)) ? FLAG_CAPTURE : FLAG_QUIET)); }
    }
    bb = b.pieces(us, BISHOP);
    while (bb) {
        int from = pop_lsb(bb);
        U64 att = bishop_attacks(from, occ) & target_mask;
        while (att) { int to = pop_lsb(att); list.add(make_move(from, to, (them_bb & bb_of(to)) ? FLAG_CAPTURE : FLAG_QUIET)); }
    }
    bb = b.pieces(us, ROOK);
    while (bb) {
        int from = pop_lsb(bb);
        U64 att = rook_attacks(from, occ) & target_mask;
        while (att) { int to = pop_lsb(att); list.add(make_move(from, to, (them_bb & bb_of(to)) ? FLAG_CAPTURE : FLAG_QUIET)); }
    }
    bb = b.pieces(us, QUEEN);
    while (bb) {
        int from = pop_lsb(bb);
        U64 att = queen_attacks(from, occ) & target_mask;
        while (att) { int to = pop_lsb(att); list.add(make_move(from, to, (them_bb & bb_of(to)) ? FLAG_CAPTURE : FLAG_QUIET)); }
    }

    int ksq = b.king_sq(us);
    U64 katt = KING_ATTACKS[ksq] & target_mask;
    while (katt) { int to = pop_lsb(katt); list.add(make_move(ksq, to, (them_bb & bb_of(to)) ? FLAG_CAPTURE : FLAG_QUIET)); }

    if (gen_quiets) {
        U8 cr = b.castling_rights();
        if (us == WHITE) {
            if ((cr & CASTLE_WK) && !(occ & (bb_of(SQ_F1) | bb_of(SQ_G1))) &&
                !b.is_square_attacked(SQ_E1, BLACK) && !b.is_square_attacked(SQ_F1, BLACK) && !b.is_square_attacked(SQ_G1, BLACK))
                list.add(make_move(SQ_E1, SQ_G1, FLAG_KING_CASTLE));
            if ((cr & CASTLE_WQ) && !(occ & (bb_of(SQ_B1) | bb_of(SQ_C1) | bb_of(SQ_D1))) &&
                !b.is_square_attacked(SQ_E1, BLACK) && !b.is_square_attacked(SQ_D1, BLACK) && !b.is_square_attacked(SQ_C1, BLACK))
                list.add(make_move(SQ_E1, SQ_C1, FLAG_QUEEN_CASTLE));
        } else {
            if ((cr & CASTLE_BK) && !(occ & (bb_of(SQ_F8) | bb_of(SQ_G8))) &&
                !b.is_square_attacked(SQ_E8, WHITE) && !b.is_square_attacked(SQ_F8, WHITE) && !b.is_square_attacked(SQ_G8, WHITE))
                list.add(make_move(SQ_E8, SQ_G8, FLAG_KING_CASTLE));
            if ((cr & CASTLE_BQ) && !(occ & (bb_of(SQ_B8) | bb_of(SQ_C8) | bb_of(SQ_D8))) &&
                !b.is_square_attacked(SQ_E8, WHITE) && !b.is_square_attacked(SQ_D8, WHITE) && !b.is_square_attacked(SQ_C8, WHITE))
                list.add(make_move(SQ_E8, SQ_C8, FLAG_QUEEN_CASTLE));
        }
    }
}

static bool is_pseudo_legal(const Board& b, Move m) {
    if (m == MOVE_NONE) return false;
    int from = move_from(m), to = move_to(m);
    if (from == to) return false;
    MoveFlag flag = move_flag(m);
    Color us = b.side_to_move();
    Piece p = b.piece_on(from);
    if (p == NO_PIECE || color_of(p) != us) return false;

    PieceType pt = type_of(p);
    Piece dst = b.piece_on(to);
    if (dst != NO_PIECE && (color_of(dst) == us || type_of(dst) == KING)) return false;

    U64 occ = b.occupancy();
    if (flag == FLAG_EP_CAPTURE) {
        return pt == PAWN && to == b.ep_square() && (PAWN_ATTACKS[us][from] & bb_of(to)) != 0ULL;
    }
    if (move_is_capture(m)) {
        if (dst == NO_PIECE) return false;
    } else {
        if (dst != NO_PIECE) return false;
    }

    if (flag == FLAG_KING_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE)
            return from == SQ_E1 && to == SQ_G1 && (b.castling_rights() & CASTLE_WK) &&
                   !(occ & (bb_of(SQ_F1) | bb_of(SQ_G1))) &&
                   !b.is_square_attacked(SQ_E1, BLACK) && !b.is_square_attacked(SQ_F1, BLACK) && !b.is_square_attacked(SQ_G1, BLACK);
        else
            return from == SQ_E8 && to == SQ_G8 && (b.castling_rights() & CASTLE_BK) &&
                   !(occ & (bb_of(SQ_F8) | bb_of(SQ_G8))) &&
                   !b.is_square_attacked(SQ_E8, WHITE) && !b.is_square_attacked(SQ_F8, WHITE) && !b.is_square_attacked(SQ_G8, WHITE);
    }
    if (flag == FLAG_QUEEN_CASTLE) {
        if (pt != KING) return false;
        if (us == WHITE)
            return from == SQ_E1 && to == SQ_C1 && (b.castling_rights() & CASTLE_WQ) &&
                   !(occ & (bb_of(SQ_B1) | bb_of(SQ_C1) | bb_of(SQ_D1))) &&
                   !b.is_square_attacked(SQ_E1, BLACK) && !b.is_square_attacked(SQ_D1, BLACK) && !b.is_square_attacked(SQ_C1, BLACK);
        else
            return from == SQ_E8 && to == SQ_C8 && (b.castling_rights() & CASTLE_BQ) &&
                   !(occ & (bb_of(SQ_B8) | bb_of(SQ_C8) | bb_of(SQ_D8))) &&
                   !b.is_square_attacked(SQ_E8, WHITE) && !b.is_square_attacked(SQ_D8, WHITE) && !b.is_square_attacked(SQ_C8, WHITE);
    }

    if (pt == PAWN) {
        int dir = (us == WHITE) ? 8 : -8;
        int promo_rank = (us == WHITE) ? 7 : 0;
        if (move_is_promo(m) != (rank_of(to) == promo_rank)) return false;
        if (flag == FLAG_DOUBLE_PUSH) {
            int start_rank = (us == WHITE) ? 1 : 6;
            return rank_of(from) == start_rank && to == from + 2 * dir && b.piece_on(from + dir) == NO_PIECE;
        }
        if (move_is_capture(m)) return (PAWN_ATTACKS[us][from] & bb_of(to)) != 0ULL;
        return to == from + dir;
    }

    if (move_is_promo(m) || flag == FLAG_DOUBLE_PUSH) return false;
    switch (pt) {
        case KNIGHT: return (KNIGHT_ATTACKS[from] & bb_of(to)) != 0ULL;
        case BISHOP: return (bishop_attacks(from, occ) & bb_of(to)) != 0ULL;
        case ROOK:   return (rook_attacks(from, occ) & bb_of(to)) != 0ULL;
        case QUEEN:  return (queen_attacks(from, occ) & bb_of(to)) != 0ULL;
        case KING:   return (KING_ATTACKS[from] & bb_of(to)) != 0ULL;
        default:     return false;
    }
}

static bool has_any_legal_move(Board& b) {
    MoveList list;
    generate_moves(b, list, GEN_ALL);
    for (int i = 0; i < list.count; ++i) {
        UndoInfo u;
        if (b.make_move(list.moves[i], u)) {
            b.unmake_move(list.moves[i], u);
            return true;
        }
    }
    return false;
}

// ============================================================================
// 6. Static Exchange Evaluation (SEE)
// ============================================================================

constexpr int SEE_VAL[PIECE_TYPE_NB] = { 0, 100, 325, 335, 500, 975, 20000 };

static bool see_ge(const Board& b, Move m, int threshold = 0) {
    int from = move_from(m), to = move_to(m);
    PieceType captured = move_is_ep(m) ? PAWN : type_of(b.piece_on(to));
    PieceType moving   = move_is_promo(m) ? move_promo_type(m) : type_of(b.piece_on(from));

    int balance = SEE_VAL[captured] - threshold;
    if (move_is_promo(m)) balance += SEE_VAL[moving] - SEE_VAL[PAWN];
    if (balance < 0) return false;

    balance -= SEE_VAL[moving];
    if (balance >= 0) return true;

    U64 occ = b.occupancy() ^ bb_of(from) ^ bb_of(to);
    if (move_is_ep(m)) {
        int cap_sq = (b.side_to_move() == WHITE) ? (to - 8) : (to + 8);
        occ ^= bb_of(cap_sq);
    }

    U64 diag = b.pieces(BISHOP) | b.pieces(QUEEN);
    U64 orth = b.pieces(ROOK)   | b.pieces(QUEEN);
    U64 attackers = b.attackers_to(to, occ) & occ;
    Color stm = ~b.side_to_move();

    while (true) {
        U64 my_att = attackers & b.pieces(stm);
        if (!my_att) break;

        PieceType pt = PAWN;
        U64 bb = 0ULL;
        for (; pt <= KING; pt = static_cast<PieceType>(pt + 1)) {
            bb = my_att & b.pieces(pt);
            if (bb) break;
        }

        int sq = lsb(bb);
        occ ^= bb_of(sq);
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) attackers |= bishop_attacks(to, occ) & diag;
        if (pt == ROOK || pt == QUEEN)                 attackers |= rook_attacks(to, occ)   & orth;
        attackers &= occ;

        stm = ~stm;
        balance = -balance - 1 - SEE_VAL[pt];
        if (balance >= 0) {
            if (pt == KING && (attackers & b.pieces(stm))) stm = ~stm;
            break;
        }
    }

    return stm != b.side_to_move();
}

// ============================================================================
// 7. Pawn Hash Table & Handcrafted Evaluation (Pure HCE v0.3)
// ============================================================================

struct PawnEntry {
    U64 key = 0ULL;
    int16_t mg = 0;
    int16_t eg = 0;
    U64 passed[2] = { 0ULL, 0ULL };
};

class PawnTable {
public:
    static constexpr size_t SIZE = 16384;
    static constexpr size_t MASK = SIZE - 1;
    PawnTable() { clear(); }
    void clear() { std::fill(entries, entries + SIZE, PawnEntry{}); }
    PawnEntry& probe(U64 key) { return entries[key & MASK]; }
private:
    PawnEntry entries[SIZE];
};

static constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = { 0, 0, 1, 1, 2, 4, 0 };
static constexpr int MAX_PHASE = 24;

static constexpr int MG_VAL[PIECE_TYPE_NB] = { 0,  95, 330, 355, 495, 1000, 0 };
static constexpr int EG_VAL[PIECE_TYPE_NB] = { 0, 100, 290, 305, 520,  945, 0 };

static constexpr int MG_PST[PIECE_TYPE_NB][64] = {
    { 0 },
    {
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0
    },
    {
       -167, -89, -34, -49,  61, -97, -15, -107,
        -73, -41,  72,  36,  23,  62,   7,  -17,
        -47,  60,  37,  65,  84, 129,  73,   44,
         -9,  17,  19,  53,  37,  69,  18,   22,
        -13,   4,  16,  13,  28,  19,  21,   -8,
        -23,  -9,  12,  10,  19,  17,  25,  -16,
        -29, -53, -12,  -3,  -1,  18, -14,  -19,
       -105, -21, -58, -33, -17, -28, -19,  -23
    },
    {
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    {
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26
    },
    {
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    {
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

static constexpr int EG_PST[PIECE_TYPE_NB][64] = {
    { 0 },
    {
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    {
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    {
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17
    },
    {
         13, 10, 18, 15, 12,  12,   8,   5,
         11, 13, 13, 11, -3,   3,   8,   3,
          7,  7,  7,  5,  4,  -3,  -5,  -3,
          4,  3, 13,  1,  2,   1,  -1,   2,
          3,  5,  8,  4, -5,  -6,  -8, -11,
         -4,  0, -5, -1, -7, -12,  -8, -16,
         -6, -6,  0,  2, -9,  -9, -11,  -3,
         -9,  2,  3, -1, -5, -13,   4, -20
    },
    {
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    {
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

static constexpr int PASSED_PAWN_MG[8] = { 0,  6, 12, 20, 36, 62,  98, 0 };
static constexpr int PASSED_PAWN_EG[8] = { 0, 12, 22, 38, 66, 108, 165, 0 };

static constexpr int CENTER_MANHATTAN[64] = {
    6, 5, 4, 3, 3, 4, 5, 6,
    5, 4, 3, 2, 2, 3, 4, 5,
    4, 3, 2, 1, 1, 2, 3, 4,
    3, 2, 1, 0, 0, 1, 2, 3,
    3, 2, 1, 0, 0, 1, 2, 3,
    4, 3, 2, 1, 1, 2, 3, 4,
    5, 4, 3, 2, 2, 3, 4, 5,
    6, 5, 4, 3, 3, 4, 5, 6
};

static int evaluate(const Board& b, PawnTable* ptable = nullptr) {
    int mg[2] = { 0, 0 };
    int eg[2] = { 0, 0 };
    int phase = 0;

    U64 occ = b.occupancy();
    U64 pawns_bb[2] = { b.pieces(WHITE, PAWN), b.pieces(BLACK, PAWN) };
    U64 all_pawns = pawns_bb[WHITE] | pawns_bb[BLACK];
    int ksq[2] = { b.king_sq(WHITE), b.king_sq(BLACK) };

    U64 pawn_att[2] = {
        ((pawns_bb[WHITE] & ~FILE_A) << 7) | ((pawns_bb[WHITE] & ~FILE_H) << 9),
        ((pawns_bb[BLACK] & ~FILE_H) >> 7) | ((pawns_bb[BLACK] & ~FILE_A) >> 9)
    };

    // 1. Pawn Structure (cached in Pawn Hash Table)
    U64 passed_bb[2] = { 0ULL, 0ULL };
    U64 pkey = b.pawn_key();
    bool pawn_hit = false;
    PawnEntry* pe = nullptr;
    if (ptable) {
        pe = &ptable->probe(pkey);
        if (pe->key == pkey && pkey != 0ULL) {
            mg[WHITE] += pe->mg;
            eg[WHITE] += pe->eg;
            passed_bb[WHITE] = pe->passed[WHITE];
            passed_bb[BLACK] = pe->passed[BLACK];
            pawn_hit = true;
        }
    }

    if (!pawn_hit) {
        int pmg[2] = { 0, 0 }, peg[2] = { 0, 0 };
        for (int ci = 0; ci < 2; ++ci) {
            Color c = static_cast<Color>(ci);
            U64 own_p = pawns_bb[ci], opp_p = pawns_bb[ci ^ 1];
            U64 bb = own_p;
            while (bb) {
                int sq = pop_lsb(bb);
                int tbl = (c == WHITE) ? flip_sq(sq) : sq;
                pmg[ci] += MG_VAL[PAWN] + MG_PST[PAWN][tbl];
                peg[ci] += EG_VAL[PAWN] + EG_PST[PAWN][tbl];

                int f = file_of(sq), r = rank_of(sq);
                U64 fm = FILE_A << f;

                // Doubled pawn (only penalize behind another friendly pawn to avoid double-counting)
                if (own_p & fm & FORWARD_RANKS[ci][r]) { pmg[ci] -= 12; peg[ci] -= 22; }

                // Isolated pawn
                bool isolated = (own_p & ADJACENT_FILES[f]) == 0;
                if (isolated) { pmg[ci] -= 12; peg[ci] -= 16; }

                // Connected / supported pawn
                bool supported = (pawn_att[ci] & bb_of(sq)) != 0ULL;
                bool phalanx   = (own_p & ADJACENT_FILES[f] & (RANK_1 << (r * 8))) != 0ULL;
                if (supported) { pmg[ci] += 11; peg[ci] += 9; }
                else if (phalanx) { pmg[ci] += 7; peg[ci] += 6; }

                // Backward pawn: no friendly pawn behind on adjacent files and stop square attacked by enemy pawn
                if (!isolated && !supported && !phalanx) {
                    int stop_sq = (c == WHITE) ? (sq + 8) : (sq - 8);
                    U64 behind_adj = ADJACENT_FILES[f] & ~FORWARD_RANKS[ci][r];
                    if ((own_p & behind_adj) == 0 && (pawn_att[ci ^ 1] & bb_of(stop_sq))) {
                        pmg[ci] -= 10; peg[ci] -= 12;
                    }
                }

                // Passed pawn detection
                if ((opp_p & PASSED_MASKS[ci][sq]) == 0 && (own_p & fm & FORWARD_RANKS[ci][r]) == 0) {
                    passed_bb[ci] |= bb_of(sq);
                }
            }
        }
        int net_mg = pmg[WHITE] - pmg[BLACK];
        int net_eg = peg[WHITE] - peg[BLACK];
        mg[WHITE] += net_mg;
        eg[WHITE] += net_eg;
        if (pe && pkey != 0ULL) {
            pe->key = pkey;
            pe->mg = static_cast<int16_t>(net_mg);
            pe->eg = static_cast<int16_t>(net_eg);
            pe->passed[WHITE] = passed_bb[WHITE];
            pe->passed[BLACK] = passed_bb[BLACK];
        }
    }

    // King zones (king ring + 1 rank forward)
    U64 king_zone[2];
    for (int ci = 0; ci < 2; ++ci) {
        U64 ring = KING_ATTACKS[ksq[ci]] | bb_of(ksq[ci]);
        U64 fwd  = (ci == WHITE) ? (ring << 8) : (ring >> 8);
        king_zone[ci] = ring | fwd;
    }
    int king_attackers[2]    = { 0, 0 };
    int king_attack_units[2] = { 0, 0 };
    U64 piece_att[2]         = { pawn_att[WHITE], pawn_att[BLACK] };
    U64 minor_att[2]         = { 0ULL, 0ULL };
    U64 rook_att_all[2]      = { 0ULL, 0ULL };

    // 2. Pieces, Mobility, Outposts, King Zone Attacks
    for (int ci = 0; ci < 2; ++ci) {
        Color c = static_cast<Color>(ci);
        Color opp = ~c;
        U64 own_p = pawns_bb[ci], opp_p = pawns_bb[opp];
        U64 mob_mask = ~(b.pieces(c) | pawn_att[opp]);

        // Knights
        U64 bb = b.pieces(c, KNIGHT);
        while (bb) {
            int sq = pop_lsb(bb);
            int tbl = (c == WHITE) ? flip_sq(sq) : sq;
            mg[ci] += MG_VAL[KNIGHT] + MG_PST[KNIGHT][tbl];
            eg[ci] += EG_VAL[KNIGHT] + EG_PST[KNIGHT][tbl];
            phase += PHASE_WEIGHT[KNIGHT];

            U64 att = KNIGHT_ATTACKS[sq];
            minor_att[ci] |= att;
            piece_att[ci] |= att;
            int mob = popcount(att & mob_mask);
            mg[ci] += (mob - 4) * 4;
            eg[ci] += (mob - 4) * 4;

            U64 kz = att & king_zone[opp];
            if (kz) {
                ++king_attackers[opp];
                king_attack_units[opp] += 2 + popcount(kz) - 1;
            }

            int rel_r = (c == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_r >= 3 && rel_r <= 5 && (opp_p & OUTPOST_MASKS[ci][sq]) == 0) {
                if (pawn_att[ci] & bb_of(sq)) { mg[ci] += 26; eg[ci] += 16; }
                else                          { mg[ci] += 10; eg[ci] += 6; }
            }
        }

        // Bishops
        bb = b.pieces(c, BISHOP);
        int b_cnt = 0;
        while (bb) {
            ++b_cnt;
            int sq = pop_lsb(bb);
            int tbl = (c == WHITE) ? flip_sq(sq) : sq;
            mg[ci] += MG_VAL[BISHOP] + MG_PST[BISHOP][tbl];
            eg[ci] += EG_VAL[BISHOP] + EG_PST[BISHOP][tbl];
            phase += PHASE_WEIGHT[BISHOP];

            U64 att = bishop_attacks(sq, occ);
            minor_att[ci] |= att;
            piece_att[ci] |= att;
            int mob = popcount(att & mob_mask);
            mg[ci] += (mob - 6) * 4;
            eg[ci] += (mob - 6) * 4;

            U64 kz = att & king_zone[opp];
            if (kz) {
                ++king_attackers[opp];
                king_attack_units[opp] += 2 + popcount(kz) - 1;
            }

            // Bishop outpost
            int rel_r = (c == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_r >= 3 && rel_r <= 5 && (pawn_att[ci] & bb_of(sq)) && (opp_p & OUTPOST_MASKS[ci][sq]) == 0) {
                mg[ci] += 16; eg[ci] += 10;
            }

            // Bad bishop penalty (friendly pawns on same square color)
            U64 same_color = (bb_of(sq) & LIGHT_SQUARES) ? LIGHT_SQUARES : DARK_SQUARES;
            int blocking_pawns = popcount(own_p & same_color);
            mg[ci] -= blocking_pawns * 2;
            eg[ci] -= blocking_pawns * 3;
        }
        if (b_cnt >= 2) { mg[ci] += 32; eg[ci] += 48; }

        // Rooks
        U64 own_rooks = b.pieces(c, ROOK);
        bb = own_rooks;
        while (bb) {
            int sq = pop_lsb(bb);
            int tbl = (c == WHITE) ? flip_sq(sq) : sq;
            mg[ci] += MG_VAL[ROOK] + MG_PST[ROOK][tbl];
            eg[ci] += EG_VAL[ROOK] + EG_PST[ROOK][tbl];
            phase += PHASE_WEIGHT[ROOK];

            int f = file_of(sq);
            U64 fm = FILE_A << f;
            if ((all_pawns & fm) == 0)      { mg[ci] += 20; eg[ci] += 8; }
            else if ((own_p & fm) == 0)     { mg[ci] += 10; eg[ci] += 4; }

            // Doubled rooks on same file
            if (popcount(own_rooks & fm) >= 2) { mg[ci] += 8; eg[ci] += 6; }

            int rel_r = (c == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_r == 6) { mg[ci] += 20; eg[ci] += 28; }

            U64 att = rook_attacks(sq, occ);
            rook_att_all[ci] |= att;
            piece_att[ci] |= att;
            int mob = popcount(att & mob_mask);
            mg[ci] += (mob - 7) * 2;
            eg[ci] += (mob - 7) * 3;

            U64 kz = att & king_zone[opp];
            if (kz) {
                ++king_attackers[opp];
                king_attack_units[opp] += 3 + popcount(kz) - 1;
            }
        }

        // Queens
        bb = b.pieces(c, QUEEN);
        while (bb) {
            int sq = pop_lsb(bb);
            int tbl = (c == WHITE) ? flip_sq(sq) : sq;
            mg[ci] += MG_VAL[QUEEN] + MG_PST[QUEEN][tbl];
            eg[ci] += EG_VAL[QUEEN] + EG_PST[QUEEN][tbl];
            phase += PHASE_WEIGHT[QUEEN];

            U64 att = queen_attacks(sq, occ);
            piece_att[ci] |= att;
            int mob = popcount(att & mob_mask);
            mg[ci] += (mob - 14) * 1;
            eg[ci] += (mob - 14) * 2;

            U64 kz = att & king_zone[opp];
            if (kz) {
                ++king_attackers[opp];
                king_attack_units[opp] += 5 + popcount(kz) - 1;
            }
        }

        // Passed Pawns (dynamic terms: king distance, path, protected/connected, rook behind)
        bb = passed_bb[ci];
        while (bb) {
            int sq = pop_lsb(bb);
            int r = rank_of(sq), f = file_of(sq);
            int rel_r = (c == WHITE) ? r : (7 - r);
            mg[ci] += PASSED_PAWN_MG[rel_r];
            eg[ci] += PASSED_PAWN_EG[rel_r];

            // Protected or connected passed pawn
            if (pawn_att[ci] & bb_of(sq)) { mg[ci] += rel_r * 4; eg[ci] += rel_r * 6; }
            if (passed_bb[ci] & ADJACENT_FILES[f]) { mg[ci] += rel_r * 3; eg[ci] += rel_r * 5; }

            if (rel_r >= 3) {
                int stop_sq = (c == WHITE) ? (sq + 8) : (sq - 8);
                eg[ci] += (chebyshev_dist(ksq[opp], stop_sq) * 5 - chebyshev_dist(ksq[ci], stop_sq) * 2) * (rel_r - 2);
                if (!(occ & bb_of(stop_sq))) {
                    eg[ci] += rel_r * 5;
                    if (!(pawn_att[opp] & bb_of(stop_sq))) eg[ci] += rel_r * 3;
                }
                // Rook behind passed pawn (Tarrasch rule)
                U64 behind_file = (FILE_A << f) & FORWARD_RANKS[opp][r];
                if (b.pieces(c, ROOK) & behind_file)   eg[ci] += 18;
                if (b.pieces(opp, ROOK) & behind_file) eg[ci] -= 18;
            }
        }

        // King PST + King Safety (MG)
        int ks = ksq[ci];
        int ktbl = (c == WHITE) ? flip_sq(ks) : ks;
        mg[ci] += MG_PST[KING][ktbl];
        eg[ci] += EG_PST[KING][ktbl];

        bool opp_has_attack_material = (b.pieces(opp, QUEEN) != 0ULL) ||
                                       (popcount(b.pieces(opp, ROOK)) >= 2) ||
                                       (b.pieces(opp, ROOK) && (b.pieces(opp, KNIGHT) | b.pieces(opp, BISHOP)));
        if (opp_has_attack_material) {
            int kf = file_of(ks), kr = rank_of(ks);
            int rel_kr = (c == WHITE) ? kr : (7 - kr);
            int safety_scale = b.pieces(opp, QUEEN) ? 4 : 2; // 4/4 with queen, 2/4 without queen

            int ks_score = 0;
            if (kf >= 3 && kf <= 4) {
                // King stuck in the center: no pawn shield bonus, only penalty
                U8 own_cr = (c == WHITE) ? (CASTLE_WK | CASTLE_WQ) : (CASTLE_BK | CASTLE_BQ);
                ks_score -= ((b.castling_rights() & own_cr) == 0) ? 34 : 12;
                U64 fm = FILE_A << kf;
                if ((own_p & fm) == 0) ks_score -= ((all_pawns & fm) == 0) ? 24 : 14;
            } else {
                // Castled / flank king: evaluate pawn shield & open files
                int f_lo = std::max(0, kf - 1), f_hi = std::min(7, kf + 1);
                int shield_r1 = (c == WHITE) ? (kr + 1) : (kr - 1);
                int shield_r2 = (c == WHITE) ? (kr + 2) : (kr - 2);
                for (int f = f_lo; f <= f_hi; ++f) {
                    U64 fm = FILE_A << f;
                    if ((own_p & fm) == 0) {
                        ks_score -= ((all_pawns & fm) == 0) ? 24 : 13;
                    } else if (rel_kr <= 1) {
                        if (shield_r1 >= 0 && shield_r1 < 8 && (own_p & bb_of(make_sq(f, shield_r1)))) ks_score += 14;
                        else if (shield_r2 >= 0 && shield_r2 < 8 && (own_p & bb_of(make_sq(f, shield_r2)))) ks_score += 6;
                        else ks_score -= 14;
                    }
                }
            }
            mg[ci] += (ks_score * safety_scale) / 4;
        }
    }

    // 3. Threats (pawn -> piece, minor -> rook/queen, rook -> queen)
    for (int ci = 0; ci < 2; ++ci) {
        Color opp = static_cast<Color>(ci ^ 1);
        U64 opp_minors = b.pieces(opp, KNIGHT) | b.pieces(opp, BISHOP);
        U64 opp_rooks  = b.pieces(opp, ROOK);
        U64 opp_queens = b.pieces(opp, QUEEN);

        int p_threats = popcount(pawn_att[ci] & (opp_minors | opp_rooks | opp_queens));
        mg[ci] += p_threats * 26;
        eg[ci] += p_threats * 18;

        int m_threats = popcount(minor_att[ci] & (opp_rooks | opp_queens));
        mg[ci] += m_threats * 22;
        eg[ci] += m_threats * 16;

        int r_threats = popcount(rook_att_all[ci] & opp_queens);
        mg[ci] += r_threats * 24;
        eg[ci] += r_threats * 18;
    }

    // 4. King Zone Attack Danger (MG) — active even without enemy queen (scaled softer)
    for (int ci = 0; ci < 2; ++ci) {
        Color opp = static_cast<Color>(ci ^ 1);
        if (king_attackers[ci] >= 2) {
            bool has_q = b.pieces(opp, QUEEN) != 0ULL;
            if (has_q || king_attack_units[ci] >= 6) {
                int raw = (king_attack_units[ci] * king_attack_units[ci]) * 2;
                int danger = std::min(360, has_q ? raw : (raw * 3) / 5);
                mg[ci] -= danger;
            }
        }
    }

    // 5. Tapered Score + Endgame Mop-up & Scaling
    int mg_phase = std::min(phase, MAX_PHASE);
    int eg_phase = MAX_PHASE - mg_phase;
    int mg_diff = mg[WHITE] - mg[BLACK];
    int eg_diff = eg[WHITE] - eg[BLACK];

    // Endgame mop-up evaluation (drive lone/weak king to edge/corner)
    if (eg_phase >= 18) {
        for (int strong_i = 0; strong_i < 2; ++strong_i) {
            int weak_i = strong_i ^ 1;
            Color strong = static_cast<Color>(strong_i);
            Color weak   = static_cast<Color>(weak_i);
            if (pawns_bb[weak_i] == 0ULL && !b.has_non_pawn_material(weak)) {
                int s_mat = popcount(b.pieces(strong, QUEEN)) * 9 + popcount(b.pieces(strong, ROOK)) * 5
                          + popcount(b.pieces(strong, BISHOP)) * 3 + popcount(b.pieces(strong, KNIGHT)) * 3;
                if (s_mat >= 5) {
                    int wk = ksq[weak_i], sk = ksq[strong_i];
                    int mopup = CENTER_MANHATTAN[wk] * 14 + (14 - manhattan_dist(sk, wk)) * 6;
                    // KBN vs K: push lone king toward corner of bishop's color
                    if (s_mat == 6 && popcount(b.pieces(strong, BISHOP)) == 1 && popcount(b.pieces(strong, KNIGHT)) == 1) {
                        bool light_b = (b.pieces(strong, BISHOP) & LIGHT_SQUARES) != 0ULL;
                        int c1 = light_b ? SQ_A8 : SQ_A1;
                        int c2 = light_b ? SQ_H1 : SQ_H8;
                        int corner_dist = std::min(manhattan_dist(wk, c1), manhattan_dist(wk, c2));
                        mopup += (7 - corner_dist) * 20;
                    }
                    eg_diff += (strong == WHITE) ? mopup : -mopup;
                }
            }
        }
    }

    // Endgame scaling (OCB & no-pawn drawish endings)
    int eg_scale = 64;
    if (b.pieces(QUEEN) == 0ULL && b.pieces(ROOK) == 0ULL && b.pieces(KNIGHT) == 0ULL &&
        popcount(b.pieces(WHITE, BISHOP)) == 1 && popcount(b.pieces(BLACK, BISHOP)) == 1) {
        bool wb_light = (b.pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0ULL;
        bool bb_light = (b.pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0ULL;
        if (wb_light != bb_light) eg_scale = 36;
    } else {
        Color lead = (eg_diff >= 0) ? WHITE : BLACK;
        if (pawns_bb[lead] == 0ULL && std::abs(eg_diff) < 420) {
            eg_scale = 24;
        }
    }
    eg_diff = (eg_diff * eg_scale) / 64;

    int score = (mg_diff * mg_phase + eg_diff * eg_phase) / MAX_PHASE;
    return (b.side_to_move() == WHITE ? score : -score) + 12;
}

// ============================================================================
// 8. 4-Way Bucket Lockless Transposition Table (Cache-Line Aligned for SMP)
// ============================================================================

enum Bound : U8 { BOUND_NONE = 0, BOUND_EXACT = 1, BOUND_LOWER = 2, BOUND_UPPER = 3 };

struct TTEntry {
    Move move = MOVE_NONE;
    int16_t score = 0;
    int8_t depth = 0;
    U8 bound = BOUND_NONE;
    U8 age = 0;
};

struct RawTTEntry {
    std::atomic<U64> key_xor_data{0ULL};
    std::atomic<U64> data{0ULL};
};

struct alignas(64) TTBucket {
    RawTTEntry slots[4];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 16) { resize(mb); }

    void resize(size_t mb) {
        mb = std::max<size_t>(1, std::min<size_t>(mb, 512));
        size_t count = (mb * 1024ULL * 1024ULL) / sizeof(TTBucket);
        size_t pow2 = 1;
        while ((pow2 << 1) <= count) pow2 <<= 1;
        table = std::make_unique<TTBucket[]>(pow2);
        size = pow2;
        mask = pow2 - 1;
        clear();
    }

    void clear() {
        for (size_t i = 0; i < size; ++i) {
            for (int s = 0; s < 4; ++s) {
                table[i].slots[s].key_xor_data.store(0ULL, std::memory_order_relaxed);
                table[i].slots[s].data.store(0ULL, std::memory_order_relaxed);
            }
        }
        age = 0;
    }

    void new_search() { age = (age + 1) & 63; }

    static int score_to_tt(int score, int ply) {
        if (score > MATE_IN_MAX_PLY) return score + ply;
        if (score < -MATE_IN_MAX_PLY) return score - ply;
        return score;
    }

    static int score_from_tt(int score, int ply) {
        if (score > MATE_IN_MAX_PLY) return score - ply;
        if (score < -MATE_IN_MAX_PLY) return score + ply;
        return score;
    }

    bool probe(U64 key, TTEntry& out) const {
        const TTBucket& bucket = table[key & mask];
        for (int s = 0; s < 4; ++s) {
            U64 d = bucket.slots[s].data.load(std::memory_order_relaxed);
            if (d == 0ULL) continue;
            U64 k = bucket.slots[s].key_xor_data.load(std::memory_order_relaxed) ^ d;
            if (k == key) {
                out.move  = static_cast<Move>(d & 0xFFFFULL);
                out.score = static_cast<int16_t>((d >> 16) & 0xFFFFULL);
                out.depth = static_cast<int8_t>((d >> 32) & 0xFFULL);
                out.bound = static_cast<U8>((d >> 40) & 3ULL);
                out.age   = static_cast<U8>((d >> 42) & 63ULL);
                return out.bound != BOUND_NONE;
            }
        }
        return false;
    }

    void store(U64 key, Move move, int score, int depth, Bound bound, int ply) {
        TTBucket& bucket = table[key & mask];
        int replace_idx = 0;
        int worst_value = 1000000;
        U64 matched_old_d = 0ULL;
        bool matched = false;

        for (int s = 0; s < 4; ++s) {
            U64 d = bucket.slots[s].data.load(std::memory_order_relaxed);
            if (d == 0ULL) {
                replace_idx = s;
                break;
            }
            U64 k = bucket.slots[s].key_xor_data.load(std::memory_order_relaxed) ^ d;
            int old_depth = static_cast<int8_t>((d >> 32) & 0xFFULL);
            U8  old_age   = static_cast<U8>((d >> 42) & 63ULL);

            if (k == key) {
                if (old_age == age && bound != BOUND_EXACT && depth < old_depth - 2) return;
                replace_idx = s;
                matched = true;
                matched_old_d = d;
                break;
            }

            int age_diff = (static_cast<int>(age) - static_cast<int>(old_age)) & 63;
            int val = old_depth - age_diff * 8;
            if (val < worst_value) {
                worst_value = val;
                replace_idx = s;
            }
        }

        Move save_move = (move != MOVE_NONE || !matched) ? move : static_cast<Move>(matched_old_d & 0xFFFFULL);
        int clamped_depth = std::clamp(depth, -120, 127);
        U64 new_d = static_cast<U64>(save_move)
                  | (static_cast<U64>(static_cast<uint16_t>(static_cast<int16_t>(score_to_tt(score, ply)))) << 16)
                  | (static_cast<U64>(static_cast<uint8_t>(static_cast<int8_t>(clamped_depth))) << 32)
                  | (static_cast<U64>(bound & 3) << 40)
                  | (static_cast<U64>(age & 63) << 42);
        bucket.slots[replace_idx].data.store(new_d, std::memory_order_relaxed);
        bucket.slots[replace_idx].key_xor_data.store(key ^ new_d, std::memory_order_relaxed);
    }

    int hashfull() const {
        size_t sample_buckets = std::min<size_t>(250, size);
        int used = 0;
        for (size_t i = 0; i < sample_buckets; ++i) {
            for (int s = 0; s < 4; ++s) {
                U64 d = table[i].slots[s].data.load(std::memory_order_relaxed);
                if (((d >> 40) & 3ULL) != BOUND_NONE && static_cast<U8>((d >> 42) & 63ULL) == age) ++used;
            }
        }
        return (sample_buckets == 250) ? used : static_cast<int>((used * 1000ULL) / (sample_buckets * 4ULL));
    }

private:
    std::unique_ptr<TTBucket[]> table;
    size_t size = 0;
    size_t mask = 0;
    U8 age = 0;
};

// ============================================================================
// 9. Search Engine (Staged MoveGen, PVS, MultiPV, Continuation/Capture History)
// ============================================================================

struct SearchLimits {
    int depth = MAX_PLY - 1;
    int64_t movetime_ms = 0;
    int64_t time_ms[2] = { 0, 0 };
    int64_t inc_ms[2]  = { 0, 0 };
    int movestogo = 0;
    uint64_t nodes = 0;
    bool infinite = false;
    int move_overhead_ms = 50;
    int multipv = 1;
};

static int LMR_TABLE[MAX_PLY][MAX_MOVES];
static void init_lmr() {
    for (int d = 1; d < MAX_PLY; ++d)
        for (int m = 1; m < MAX_MOVES; ++m)
            LMR_TABLE[d][m] = static_cast<int>(0.75 + std::log(d) * std::log(m) / 2.25);
}

class SearchWorker {
public:
    SearchWorker(TranspositionTable& tt_ref, int tid) : tt(tt_ref), thread_id(tid) { clear(); }

    void clear() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(capture_history, 0, sizeof(capture_history));
        std::memset(cont_history, 0, sizeof(cont_history));
        std::memset(countermoves, 0, sizeof(countermoves));
        std::memset(pv_table, 0, sizeof(pv_table));
        std::memset(pv_length, 0, sizeof(pv_length));
        std::memset(eval_stack, 0, sizeof(eval_stack));
        pawn_table.clear();
    }

    void decay_history() {
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history[c][f][t] /= 2;
        for (int c = 0; c < 2; ++c)
            for (int p = 0; p < PIECE_TYPE_NB; ++p)
                for (int t = 0; t < 64; ++t)
                    for (int v = 0; v < PIECE_TYPE_NB; ++v)
                        capture_history[c][p][t][v] /= 2;
        for (int p1 = 0; p1 < 12; ++p1)
            for (int t1 = 0; t1 < 64; ++t1)
                for (int p2 = 0; p2 < 12; ++p2)
                    for (int t2 = 0; t2 < 64; ++t2)
                        cont_history[p1][t1][p2][t2] = static_cast<int16_t>(cont_history[p1][t1][p2][t2] / 2);
        std::memset(killers, 0, sizeof(killers));
    }

    uint64_t nodes() const { return nodes_searched.load(std::memory_order_relaxed); }

    Move run(Board b, const SearchLimits& limits, std::atomic<bool>& stop_flag,
             const std::vector<SearchWorker*>* all_workers, bool uci_output) {
        stop_ptr = &stop_flag;
        workers_ptr = all_workers;
        stopped = false;
        nodes_searched.store(0, std::memory_order_relaxed);
        node_limit = limits.nodes;
        start_time = std::chrono::steady_clock::now();
        decay_history();

        has_time_limit = false;
        hard_time_ms = soft_time_ms = base_soft_ms = 0;
        Color us = b.side_to_move();

        if (thread_id == 0 && !limits.infinite) {
            if (limits.movetime_ms > 0) {
                has_time_limit = true;
                hard_time_ms = std::max<int64_t>(1, limits.movetime_ms - limits.move_overhead_ms);
                soft_time_ms = base_soft_ms = hard_time_ms;
            } else if (limits.time_ms[us] > 0) {
                has_time_limit = true;
                int64_t rem = std::max<int64_t>(1, limits.time_ms[us] - limits.move_overhead_ms);
                int mtg = limits.movestogo > 0 ? limits.movestogo : 28;
                int64_t base = rem / mtg + (limits.inc_ms[us] * 3) / 4;
                base_soft_ms = std::clamp<int64_t>(base, 1, rem / 2 + 1);
                soft_time_ms = base_soft_ms;
                hard_time_ms = std::clamp<int64_t>(base * 3, base_soft_ms, (rem * 3) / 4 + 1);
            }
        }

        // Collect all legal root moves
        std::vector<Move> legal_root;
        {
            MoveList list;
            generate_moves(b, list, GEN_ALL);
            for (int i = 0; i < list.count; ++i) {
                UndoInfo u;
                if (b.make_move(list.moves[i], u)) {
                    legal_root.push_back(list.moves[i]);
                    b.unmake_move(list.moves[i], u);
                }
            }
        }

        if (legal_root.empty()) return MOVE_NONE;

        int max_depth = std::clamp(limits.depth, 1, MAX_PLY - 1);
        int mpv = (thread_id == 0) ? std::clamp(limits.multipv, 1, static_cast<int>(legal_root.size())) : 1;
        Move best_move = legal_root[0];
        std::vector<int> prev_scores(mpv, 0);
        int stability_count = 0;

        for (int depth = 1; depth <= max_depth; ++depth) {
            if (thread_id > 0 && depth > 3 && ((depth + thread_id) & 3) == 0 && depth < max_depth) {
                continue;
            }

            seldepth = 0;
            root_excluded.clear();
            Move iter_best = MOVE_NONE;
            int iter_best_score = 0;

            for (int pv_idx = 0; pv_idx < mpv; ++pv_idx) {
                int score = 0;
                if (depth >= 5 && pv_idx == 0) {
                    int delta = 25 + (thread_id & 3) * 8;
                    int alpha = std::max(-INF_SCORE, prev_scores[0] - delta);
                    int beta  = std::min( INF_SCORE, prev_scores[0] + delta);
                    while (true) {
                        score = negamax(b, depth, alpha, beta, 0, true, MOVE_NONE, NO_PIECE);
                        if (stopped) break;
                        if (score <= alpha) {
                            beta = (alpha + beta) / 2;
                            alpha = std::max(-INF_SCORE, alpha - delta);
                            delta = std::min(INF_SCORE, delta * 2);
                        } else if (score >= beta) {
                            beta = std::min(INF_SCORE, beta + delta);
                            delta = std::min(INF_SCORE, delta * 2);
                        } else {
                            break;
                        }
                    }
                } else {
                    score = negamax(b, depth, -INF_SCORE, INF_SCORE, 0, true, MOVE_NONE, NO_PIECE);
                }

                if (stopped && depth > 1) break;

                if (pv_length[0] > 0 && pv_table[0][0] != MOVE_NONE) {
                    Move pv_m = pv_table[0][0];
                    root_excluded.push_back(pv_m);
                    prev_scores[pv_idx] = score;
                    if (pv_idx == 0) {
                        iter_best = pv_m;
                        iter_best_score = score;
                    }
                }

                if (thread_id == 0 && uci_output) {
                    auto now = std::chrono::steady_clock::now();
                    int64_t elapsed = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count());
                    uint64_t total_nodes = get_total_nodes();
                    uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

                    std::ostringstream oss;
                    oss << "info depth " << depth << " seldepth " << seldepth;
                    if (mpv > 1) oss << " multipv " << (pv_idx + 1);
                    oss << " score ";
                    if (score > MATE_IN_MAX_PLY)      oss << "mate " << (MATE_SCORE - score + 1) / 2;
                    else if (score < -MATE_IN_MAX_PLY) oss << "mate -" << (MATE_SCORE + score + 1) / 2;
                    else                              oss << "cp " << score;
                    oss << " nodes " << total_nodes
                        << " nps " << nps
                        << " hashfull " << tt.hashfull()
                        << " time " << elapsed << " pv";
                    for (int i = 0; i < pv_length[0]; ++i) oss << ' ' << move_to_uci(pv_table[0][i]);

                    std::lock_guard<std::mutex> lock(io_mutex);
                    std::cout << oss.str() << std::endl;
                }
            }

            if (stopped && depth > 1) break;

            if (iter_best != MOVE_NONE) {
                bool changed = (iter_best != best_move);
                int score_drop = prev_scores[0] - iter_best_score;
                best_move = iter_best;

                if (thread_id == 0 && has_time_limit && limits.movetime_ms == 0) {
                    if (changed || score_drop > 35) {
                        stability_count = 0;
                        soft_time_ms = std::min(hard_time_ms, (base_soft_ms * 3) / 2);
                    } else {
                        ++stability_count;
                        if (stability_count >= 4) {
                            soft_time_ms = std::max<int64_t>(1, (base_soft_ms * 3) / 4);
                        } else {
                            soft_time_ms = base_soft_ms;
                        }
                    }
                }
            }

            if (thread_id == 0) {
                auto now = std::chrono::steady_clock::now();
                int64_t elapsed = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count());

                // Only one legal move: don't waste clock time
                if (has_time_limit && legal_root.size() == 1 && depth >= 4) break;
                if (has_time_limit && elapsed >= soft_time_ms) break;
                if (mpv == 1 && std::abs(iter_best_score) > MATE_IN_MAX_PLY && depth >= 4) break;
            }
        }

        return best_move;
    }

private:
    enum PickStage : int {
        STAGE_TT = 0,
        STAGE_GEN_CAPS,
        STAGE_GOOD_CAPS,
        STAGE_KILLER1,
        STAGE_KILLER2,
        STAGE_COUNTERMOVE,
        STAGE_GEN_QUIETS,
        STAGE_QUIETS,
        STAGE_BAD_CAPS,
        STAGE_DONE
    };

    struct MovePicker {
        const Board& b;
        const SearchWorker& w;
        Move tt_move;
        Move k1, k2, cm;
        Move prev_move;
        Piece prev_piece;
        bool qsearch_only;
        PickStage stage;
        MoveList list;
        Move bad_caps[MAX_MOVES];
        int bad_cap_scores[MAX_MOVES];
        int bad_cap_count = 0;
        int idx = 0;

        MovePicker(const Board& brd, const SearchWorker& wrk, Move ttm, Move prev_m, Piece prev_p, int ply, bool qs)
            : b(brd), w(wrk), tt_move(ttm), prev_move(prev_m), prev_piece(prev_p), qsearch_only(qs) {
            Color us = b.side_to_move();
            k1 = (ply < MAX_PLY) ? w.killers[ply][0] : MOVE_NONE;
            k2 = (ply < MAX_PLY) ? w.killers[ply][1] : MOVE_NONE;
            cm = (prev_m != MOVE_NONE) ? w.countermoves[us][move_from(prev_m)][move_to(prev_m)] : MOVE_NONE;
            stage = (tt_move != MOVE_NONE && is_pseudo_legal(b, tt_move) &&
                     (!qsearch_only || move_is_capture(tt_move) || move_is_promo(tt_move)))
                    ? STAGE_TT : STAGE_GEN_CAPS;
        }

        Move next() {
            while (true) {
                switch (stage) {
                    case STAGE_TT:
                        stage = STAGE_GEN_CAPS;
                        return tt_move;

                    case STAGE_GEN_CAPS: {
                        generate_moves(b, list, GEN_CAPTURES);
                        Color us = b.side_to_move();
                        for (int i = 0; i < list.count; ++i) {
                            Move m = list.moves[i];
                            PieceType att = type_of(b.piece_on(move_from(m)));
                            PieceType vic = move_is_ep(m) ? PAWN : type_of(b.piece_on(move_to(m)));
                            int sc = SEE_VAL[vic] * 10 - SEE_VAL[att] + w.capture_history[us][att][move_to(m)][vic];
                            if (move_is_promo(m)) sc += SEE_VAL[move_promo_type(m)] * 8;
                            list.scores[i] = sc;
                        }
                        idx = 0;
                        stage = STAGE_GOOD_CAPS;
                        continue;
                    }

                    case STAGE_GOOD_CAPS: {
                        while (idx < list.count) {
                            Move m = pick_best(list, idx++);
                            if (m == tt_move) continue;
                            if (move_is_promo(m) || see_ge(b, m, 0)) return m;
                            if (!qsearch_only) {
                                bad_caps[bad_cap_count] = m;
                                bad_cap_scores[bad_cap_count] = list.scores[idx - 1];
                                ++bad_cap_count;
                            }
                        }
                        if (qsearch_only) { stage = STAGE_DONE; return MOVE_NONE; }
                        stage = STAGE_KILLER1;
                        continue;
                    }

                    case STAGE_KILLER1:
                        stage = STAGE_KILLER2;
                        if (k1 != MOVE_NONE && k1 != tt_move && !move_is_capture(k1) && !move_is_promo(k1) && is_pseudo_legal(b, k1))
                            return k1;
                        continue;

                    case STAGE_KILLER2:
                        stage = STAGE_COUNTERMOVE;
                        if (k2 != MOVE_NONE && k2 != tt_move && k2 != k1 && !move_is_capture(k2) && !move_is_promo(k2) && is_pseudo_legal(b, k2))
                            return k2;
                        continue;

                    case STAGE_COUNTERMOVE:
                        stage = STAGE_GEN_QUIETS;
                        if (cm != MOVE_NONE && cm != tt_move && cm != k1 && cm != k2 &&
                            !move_is_capture(cm) && !move_is_promo(cm) && is_pseudo_legal(b, cm))
                            return cm;
                        continue;

                    case STAGE_GEN_QUIETS: {
                        generate_moves(b, list, GEN_QUIETS);
                        Color us = b.side_to_move();
                        bool has_prev = (prev_move != MOVE_NONE && prev_piece != NO_PIECE);
                        int p_idx = has_prev ? piece_idx(prev_piece) : 0;
                        int p_to  = has_prev ? move_to(prev_move) : 0;
                        for (int i = 0; i < list.count; ++i) {
                            Move m = list.moves[i];
                            int sc = w.history[us][move_from(m)][move_to(m)];
                            if (has_prev) {
                                Piece mp = b.piece_on(move_from(m));
                                if (mp != NO_PIECE) sc += w.cont_history[p_idx][p_to][piece_idx(mp)][move_to(m)];
                            }
                            list.scores[i] = sc;
                        }
                        idx = 0;
                        stage = STAGE_QUIETS;
                        continue;
                    }

                    case STAGE_QUIETS: {
                        while (idx < list.count) {
                            Move m = pick_best(list, idx++);
                            if (m == tt_move || m == k1 || m == k2 || m == cm) continue;
                            return m;
                        }
                        idx = 0;
                        stage = STAGE_BAD_CAPS;
                        continue;
                    }

                    case STAGE_BAD_CAPS: {
                        if (idx < bad_cap_count) return bad_caps[idx++];
                        stage = STAGE_DONE;
                        return MOVE_NONE;
                    }

                    case STAGE_DONE:
                        return MOVE_NONE;
                }
            }
        }

        static Move pick_best(MoveList& l, int start_idx) {
            int best_i = start_idx, best_s = l.scores[start_idx];
            for (int i = start_idx + 1; i < l.count; ++i) {
                if (l.scores[i] > best_s) { best_s = l.scores[i]; best_i = i; }
            }
            if (best_i != start_idx) {
                std::swap(l.moves[start_idx], l.moves[best_i]);
                std::swap(l.scores[start_idx], l.scores[best_i]);
            }
            return l.moves[start_idx];
        }
    };

    uint64_t get_total_nodes() const {
        if (!workers_ptr) return nodes();
        uint64_t sum = 0;
        for (const auto* w : *workers_ptr) sum += w->nodes();
        return sum;
    }

    inline void update_history_val(int& h, int bonus) {
        int clamped = std::clamp(bonus, -16384, 16384);
        h += clamped - (h * std::abs(clamped)) / 16384;
    }

    inline void update_cont_val(int16_t& h, int bonus) {
        int clamped = std::clamp(bonus, -16384, 16384);
        int cur = h;
        cur += clamped - (cur * std::abs(clamped)) / 16384;
        h = static_cast<int16_t>(std::clamp(cur, -16384, 16384));
    }

    void check_time() {
        if (stop_ptr && stop_ptr->load(std::memory_order_relaxed)) { stopped = true; return; }
        uint64_t n = nodes_searched.load(std::memory_order_relaxed);
        if (thread_id == 0 && node_limit > 0 && (n & 1023ULL) == 0 && get_total_nodes() >= node_limit) {
            stopped = true;
            return;
        }
        if (has_time_limit && (n & 2047ULL) == 0) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() >= hard_time_ms)
                stopped = true;
        }
    }

    int qsearch(Board& b, int alpha, int beta, int ply) {
        check_time();
        if (stopped) return 0;

        bool is_pv = (beta - alpha) > 1;
        nodes_searched.fetch_add(1, std::memory_order_relaxed);
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return evaluate(b, &pawn_table);

        bool in_chk = b.in_check();

        // TT probe in qsearch
        TTEntry tte;
        Move tt_move = MOVE_NONE;
        if (tt.probe(b.hash_key(), tte)) {
            tt_move = tte.move;
            if (!is_pv) {
                int tt_score = TranspositionTable::score_from_tt(tte.score, ply);
                if (tte.bound == BOUND_EXACT) return tt_score;
                if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
                if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        int orig_alpha = alpha;
        int best_score = -INF_SCORE;
        Move best_move = MOVE_NONE;

        if (!in_chk) {
            int stand_pat = evaluate(b, &pawn_table);
            best_score = stand_pat;
            if (stand_pat >= beta) return beta;
            if (stand_pat > alpha) alpha = stand_pat;

            // Delta pruning (widened if friendly pawn is on 7th/2nd rank ready to promote)
            Color us = b.side_to_move();
            bool has_promo_pawn = (b.pieces(us, PAWN) & (us == WHITE ? RANK_7 : RANK_2)) != 0ULL;
            int big_delta = has_promo_pawn ? 1900 : 1025;
            if (stand_pat + big_delta < alpha) return alpha;
        }

        // When in check, search all legal evasions; otherwise captures/promotions only
        MovePicker picker(b, *this, tt_move, MOVE_NONE, NO_PIECE, ply, !in_chk);
        int legal_moves = 0;

        while (true) {
            Move m = picker.next();
            if (m == MOVE_NONE) break;

            UndoInfo undo;
            if (!b.make_move(m, undo)) continue;
            ++legal_moves;

            int score = -qsearch(b, -beta, -alpha, ply + 1);
            b.unmake_move(m, undo);

            if (stopped) return 0;
            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) break;
                }
            }
        }

        if (in_chk && legal_moves == 0) return -MATE_SCORE + ply;

        Bound bound = (best_score >= beta) ? BOUND_LOWER : ((best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER);
        tt.store(b.hash_key(), best_move, best_score, in_chk ? 0 : -1, bound, ply);
        return best_score;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply, bool do_null, Move prev_move, Piece prev_piece) {
        pv_length[ply] = ply;
        check_time();
        if (stopped) return 0;

        bool is_root = (ply == 0);
        bool is_pv   = (beta - alpha) > 1;

        if (!is_root) {
            if (b.is_repetition() || b.is_insufficient_material()) return 0;
            if (b.is_draw_50()) {
                if (b.in_check() && !has_any_legal_move(b)) return -MATE_SCORE + ply;
                return 0;
            }
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,   MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        if (ply >= MAX_PLY - 1) return evaluate(b, &pawn_table);

        bool in_chk = b.in_check();
        if (in_chk) ++depth;
        if (depth <= 0) return qsearch(b, alpha, beta, ply);

        nodes_searched.fetch_add(1, std::memory_order_relaxed);
        if (ply > seldepth) seldepth = ply;

        TTEntry tte;
        Move tt_move = MOVE_NONE;
        bool tt_hit = tt.probe(b.hash_key(), tte);
        int tt_score = 0;
        if (tt_hit) {
            tt_move = tte.move;
            tt_score = TranspositionTable::score_from_tt(tte.score, ply);
            if (!is_pv && !is_root && tte.depth >= depth) {
                if (tte.bound == BOUND_EXACT) return tt_score;
                if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
                if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        // Internal Iterative Reductions (IIR)
        if (depth >= 4 && tt_move == MOVE_NONE && !in_chk) --depth;

        int static_eval = in_chk ? EVAL_NONE : evaluate(b, &pawn_table);
        eval_stack[ply] = static_eval;

        // Refine static eval using TT score when available
        int eval = static_eval;
        if (!in_chk && tt_hit && std::abs(tt_score) < MATE_IN_MAX_PLY) {
            if (tte.bound == BOUND_EXACT ||
                (tte.bound == BOUND_LOWER && tt_score > eval) ||
                (tte.bound == BOUND_UPPER && tt_score < eval)) {
                eval = tt_score;
            }
        }

        bool improving = false;
        if (!in_chk) {
            if (ply >= 2 && eval_stack[ply - 2] != EVAL_NONE)      improving = static_eval > eval_stack[ply - 2];
            else if (ply >= 4 && eval_stack[ply - 4] != EVAL_NONE) improving = static_eval > eval_stack[ply - 4];
        }

        // Reverse Futility Pruning
        if (!is_pv && !in_chk && depth <= 6 && std::abs(beta) < MATE_IN_MAX_PLY) {
            int rfp_margin = 85 * depth - (improving ? 25 : 0);
            if (eval - rfp_margin >= beta) return eval;
        }

        // Razoring
        if (!is_pv && !in_chk && depth <= 2 && eval + 300 * depth <= alpha) {
            int rscore = qsearch(b, alpha, alpha + 1, ply);
            if (stopped) return 0;
            if (rscore <= alpha) return rscore;
        }

        // Null Move Pruning
        if (do_null && !is_pv && !in_chk && depth >= 3 &&
            b.has_non_pawn_material(b.side_to_move()) && eval >= beta) {
            int R = 2 + depth / 4 + std::min(2, (eval - beta) / 200);
            UndoInfo undo;
            b.make_null_move(undo);
            int score = -negamax(b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, MOVE_NONE, NO_PIECE);
            b.unmake_null_move(undo);
            if (stopped) return 0;
            if (score >= beta && score < MATE_IN_MAX_PLY) return beta;
        }

        MovePicker picker(b, *this, tt_move, prev_move, prev_piece, ply, false);

        int orig_alpha = alpha;
        Move best_move = MOVE_NONE;
        int best_score = -INF_SCORE;
        int legal_moves = 0;

        Move quiet_tried[MAX_MOVES];
        Piece quiet_pieces[MAX_MOVES];
        int quiet_count = 0;

        Move cap_tried[MAX_MOVES];
        PieceType cap_att[MAX_MOVES];
        PieceType cap_vic[MAX_MOVES];
        int cap_count = 0;

        Color us = b.side_to_move();
        Move cm = (prev_move != MOVE_NONE) ? countermoves[us][move_from(prev_move)][move_to(prev_move)] : MOVE_NONE;

        while (true) {
            Move m = picker.next();
            if (m == MOVE_NONE) break;

            // MultiPV root exclusion
            if (is_root && !root_excluded.empty()) {
                bool skip = false;
                for (Move ex : root_excluded) {
                    if (ex == m) { skip = true; break; }
                }
                if (skip) continue;
            }

            bool is_quiet = !move_is_capture(m) && !move_is_promo(m);
            bool is_killer_or_cm = (ply < MAX_PLY && (m == killers[ply][0] || m == killers[ply][1])) || (m == cm);
            Piece moving_piece = b.piece_on(move_from(m));
            PieceType victim_pt = move_is_ep(m) ? PAWN : type_of(b.piece_on(move_to(m)));

            // SEE pruning on bad captures (before make_move)
            if (!is_root && !is_pv && !in_chk && legal_moves > 0 && best_score > -MATE_IN_MAX_PLY &&
                !is_quiet && !move_is_promo(m) && depth <= 4 && !see_ge(b, m, -85 * depth)) {
                continue;
            }

            UndoInfo undo;
            if (!b.make_move(m, undo)) continue;
            ++legal_moves;

            bool gives_check = b.in_check();

            // Late Move Pruning & Futility Pruning (never prune first legal move, checks, killers, or countermoves)
            if (!is_root && !is_pv && !in_chk && !gives_check && legal_moves > 1 &&
                best_score > -MATE_IN_MAX_PLY && is_quiet && !is_killer_or_cm) {
                int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                if (depth <= 4 && quiet_count >= lmp_limit) {
                    b.unmake_move(m, undo);
                    continue;
                }
                if (depth <= 3 && eval + 115 * depth <= alpha) {
                    b.unmake_move(m, undo);
                    continue;
                }
            }

            if (is_quiet) {
                quiet_tried[quiet_count] = m;
                quiet_pieces[quiet_count] = moving_piece;
                ++quiet_count;
            } else if (move_is_capture(m)) {
                cap_tried[cap_count] = m;
                cap_att[cap_count]   = type_of(moving_piece);
                cap_vic[cap_count]   = victim_pt;
                ++cap_count;
            }

            int score;
            if (legal_moves == 1) {
                score = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true, m, moving_piece);
            } else {
                int reduction = 0;
                if (depth >= 3 && legal_moves >= 3 && is_quiet && !in_chk && !gives_check) {
                    reduction = LMR_TABLE[std::min(depth, MAX_PLY - 1)][std::min(legal_moves, MAX_MOVES - 1)];
                    if (is_pv) --reduction;
                    if (!improving) ++reduction;
                    if (is_killer_or_cm) --reduction;
                    int h_score = history[us][move_from(m)][move_to(m)];
                    if (prev_move != MOVE_NONE && prev_piece != NO_PIECE && moving_piece != NO_PIECE)
                        h_score += cont_history[piece_idx(prev_piece)][move_to(prev_move)][piece_idx(moving_piece)][move_to(m)];
                    reduction -= h_score / 8192;
                    reduction = std::clamp(reduction, 0, depth - 2);
                }

                score = -negamax(b, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true, m, moving_piece);
                if (score > alpha && reduction > 0)
                    score = -negamax(b, depth - 1, -alpha - 1, -alpha, ply + 1, true, m, moving_piece);
                if (score > alpha && score < beta)
                    score = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true, m, moving_piece);
            }

            b.unmake_move(m, undo);
            if (stopped) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m;

                if (score > alpha) {
                    alpha = score;
                    pv_table[ply][ply] = m;
                    for (int j = ply + 1; j < pv_length[ply + 1]; ++j) pv_table[ply][j] = pv_table[ply + 1][j];
                    pv_length[ply] = pv_length[ply + 1];

                    if (alpha >= beta) {
                        int bonus = std::min(1600, depth * depth * 16);
                        if (is_quiet) {
                            if (ply < MAX_PLY && killers[ply][0] != m) {
                                killers[ply][1] = killers[ply][0];
                                killers[ply][0] = m;
                            }
                            if (prev_move != MOVE_NONE) {
                                countermoves[us][move_from(prev_move)][move_to(prev_move)] = m;
                            }
                            update_history_val(history[us][move_from(m)][move_to(m)], bonus);
                            if (prev_move != MOVE_NONE && prev_piece != NO_PIECE && moving_piece != NO_PIECE) {
                                update_cont_val(cont_history[piece_idx(prev_piece)][move_to(prev_move)][piece_idx(moving_piece)][move_to(m)], bonus);
                            }
                            for (int q = 0; q < quiet_count - 1; ++q) {
                                Move qm = quiet_tried[q];
                                update_history_val(history[us][move_from(qm)][move_to(qm)], -bonus);
                                if (prev_move != MOVE_NONE && prev_piece != NO_PIECE && quiet_pieces[q] != NO_PIECE) {
                                    update_cont_val(cont_history[piece_idx(prev_piece)][move_to(prev_move)][piece_idx(quiet_pieces[q])][move_to(qm)], -bonus);
                                }
                            }
                        } else if (move_is_capture(m)) {
                            update_history_val(capture_history[us][type_of(moving_piece)][move_to(m)][victim_pt], bonus);
                            for (int c = 0; c < cap_count - 1; ++c) {
                                update_history_val(capture_history[us][cap_att[c]][move_to(cap_tried[c])][cap_vic[c]], -bonus);
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (legal_moves == 0) return in_chk ? (-MATE_SCORE + ply) : 0;

        if (!is_root || root_excluded.empty()) {
            Bound bound = BOUND_EXACT;
            if (best_score <= orig_alpha) bound = BOUND_UPPER;
            else if (best_score >= beta)  bound = BOUND_LOWER;
            tt.store(b.hash_key(), best_move, best_score, depth, bound, ply);
        }
        return best_score;
    }

    TranspositionTable& tt;
    int thread_id;
    std::atomic<bool>* stop_ptr = nullptr;
    const std::vector<SearchWorker*>* workers_ptr = nullptr;
    bool stopped = false;

    std::atomic<uint64_t> nodes_searched{0};
    uint64_t node_limit = 0;
    int seldepth = 0;

    std::chrono::steady_clock::time_point start_time;
    int64_t hard_time_ms = 0;
    int64_t soft_time_ms = 0;
    int64_t base_soft_ms = 0;
    bool has_time_limit = false;

    std::vector<Move> root_excluded;
    PawnTable pawn_table;

    Move killers[MAX_PLY][2];
    int history[2][64][64];
    int capture_history[2][PIECE_TYPE_NB][64][PIECE_TYPE_NB];
    int16_t cont_history[12][64][12][64];
    Move countermoves[2][64][64];
    Move pv_table[MAX_PLY][MAX_PLY];
    int pv_length[MAX_PLY];
    int eval_stack[MAX_PLY];
};

// ============================================================================
// 10. UCI Loop, Persistent Lazy SMP Pool, Perft & Bench
// ============================================================================

static std::string to_lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

static int safe_stoi(const std::string& s, int fallback) {
    try {
        size_t pos = 0;
        int val = std::stoi(s, &pos);
        return (pos > 0) ? val : fallback;
    } catch (...) {
        return fallback;
    }
}

static uint64_t perft(Board& b, int depth) {
    if (depth == 0) return 1ULL;
    MoveList list;
    generate_moves(b, list, GEN_ALL);
    uint64_t nodes = 0ULL;
    for (int i = 0; i < list.count; ++i) {
        UndoInfo u;
        if (!b.make_move(list.moves[i], u)) continue;
        nodes += perft(b, depth - 1);
        b.unmake_move(list.moves[i], u);
    }
    return nodes;
}

static Move parse_uci_move(Board& b, const std::string& str) {
    MoveList list;
    generate_moves(b, list, GEN_ALL);
    for (int i = 0; i < list.count; ++i) {
        if (move_to_uci(list.moves[i]) == str) {
            UndoInfo u;
            if (b.make_move(list.moves[i], u)) {
                b.unmake_move(list.moves[i], u);
                return list.moves[i];
            }
        }
    }
    return MOVE_NONE;
}

static void run_bench(TranspositionTable& tt, int depth) {
    static const char* BENCH_FENS[] = {
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"
    };

    tt.clear();
    auto worker = std::make_unique<SearchWorker>(tt, 0);
    std::atomic<bool> stop_flag{false};
    SearchLimits lim;
    lim.depth = std::clamp(depth, 1, MAX_PLY - 1);

    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        Board b;
        b.set_fen(fen);
        tt.new_search();
        worker->run(b, lim, stop_flag, nullptr, false);
        total_nodes += worker->nodes();
    }
    auto t1 = std::chrono::steady_clock::now();
    int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    std::lock_guard<std::mutex> lock(io_mutex);
    std::cout << total_nodes << " nodes " << (total_nodes * 1000ULL / static_cast<uint64_t>(ms))
              << " nps (" << ms << " ms)" << std::endl;
}

static void uci_loop() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Board board;
    TranspositionTable tt(16);
    int move_overhead = 50;
    int num_threads = 1;
    int multipv = 1;

    // Persistent worker pool so history/countermoves survive across moves
    std::vector<std::unique_ptr<SearchWorker>> worker_pool;
    auto ensure_workers = [&](int count) {
        if (static_cast<int>(worker_pool.size()) != count) {
            worker_pool.clear();
            worker_pool.reserve(count);
            for (int i = 0; i < count; ++i)
                worker_pool.push_back(std::make_unique<SearchWorker>(tt, i));
        }
    };
    ensure_workers(num_threads);

    std::atomic<bool> stop_flag{false};
    std::thread coordinator;

    auto join_search = [&]() {
        stop_flag.store(true, std::memory_order_relaxed);
        if (coordinator.joinable()) coordinator.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "uci") {
            std::lock_guard<std::mutex> lock(io_mutex);
            std::cout << "id name " << ENGINE_NAME << " " << ENGINE_VERSION << "\n"
                      << "id author " << ENGINE_AUTHOR << "\n"
                      << "option name Hash type spin default 16 min 1 max 512\n"
                      << "option name Clear Hash type button\n"
                      << "option name Threads type spin default 1 min 1 max " << MAX_THREADS << "\n"
                      << "option name MultiPV type spin default 1 min 1 max " << MAX_MULTIPV << "\n"
                      << "option name Move Overhead type spin default 50 min 0 max 2000\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::lock_guard<std::mutex> lock(io_mutex);
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            join_search();
            tt.clear();
            for (auto& w : worker_pool) w->clear();
            board.set_fen(STARTPOS_FEN);
        } else if (cmd == "setoption") {
            std::string token, name, value;
            while (iss >> token) {
                if (to_lower_str(token) == "name") {
                    name.clear();
                    while (iss >> token && to_lower_str(token) != "value") {
                        if (!name.empty()) name += ' ';
                        name += token;
                    }
                    if (to_lower_str(token) == "value") { std::getline(iss >> std::ws, value); break; }
                }
            }
            std::string lname = to_lower_str(name);
            if (lname == "hash" && !value.empty()) {
                join_search();
                int mb = std::clamp(safe_stoi(value, 16), 1, 512);
                tt.resize(static_cast<size_t>(mb));
            } else if (lname == "clear hash") {
                join_search();
                tt.clear();
                for (auto& w : worker_pool) w->clear();
            } else if (lname == "threads" && !value.empty()) {
                join_search();
                num_threads = std::clamp(safe_stoi(value, num_threads), 1, MAX_THREADS);
                ensure_workers(num_threads);
            } else if (lname == "multipv" && !value.empty()) {
                join_search();
                multipv = std::clamp(safe_stoi(value, multipv), 1, MAX_MULTIPV);
            } else if (lname == "move overhead" && !value.empty()) {
                move_overhead = std::clamp(safe_stoi(value, move_overhead), 0, 2000);
            }
        } else if (cmd == "position") {
            join_search();
            std::string sub;
            iss >> sub;
            if (sub == "startpos") {
                board.set_fen(STARTPOS_FEN);
                iss >> sub;
            } else if (sub == "fen") {
                std::string fen, part;
                while (iss >> part && part != "moves") {
                    if (!fen.empty()) fen += ' ';
                    fen += part;
                }
                board.set_fen(fen);
                sub = part;
            }
            if (sub == "moves") {
                std::string mstr;
                while (iss >> mstr) {
                    Move m = parse_uci_move(board, mstr);
                    if (m != MOVE_NONE) { UndoInfo u; board.make_move(m, u); }
                }
            }
        } else if (cmd == "go") {
            join_search();
            SearchLimits lim;
            lim.move_overhead_ms = move_overhead;
            lim.multipv = multipv;
            std::string tok;
            while (iss >> tok) {
                if (tok == "depth")          iss >> lim.depth;
                else if (tok == "movetime")  iss >> lim.movetime_ms;
                else if (tok == "wtime")     iss >> lim.time_ms[WHITE];
                else if (tok == "btime")     iss >> lim.time_ms[BLACK];
                else if (tok == "winc")      iss >> lim.inc_ms[WHITE];
                else if (tok == "binc")      iss >> lim.inc_ms[BLACK];
                else if (tok == "movestogo") iss >> lim.movestogo;
                else if (tok == "nodes")     iss >> lim.nodes;
                else if (tok == "infinite")  lim.infinite = true;
            }

            ensure_workers(num_threads);
            stop_flag.store(false, std::memory_order_relaxed);
            tt.new_search();
            Board search_board = board;

            std::vector<SearchWorker*> raw_ptrs;
            raw_ptrs.reserve(worker_pool.size());
            for (auto& w : worker_pool) raw_ptrs.push_back(w.get());

            coordinator = std::thread([search_board, lim, &stop_flag, raw_ptrs]() {
                std::vector<std::thread> helpers;
                for (size_t i = 1; i < raw_ptrs.size(); ++i) {
                    helpers.emplace_back([w = raw_ptrs[i], search_board, lim, &stop_flag]() {
                        w->run(search_board, lim, stop_flag, nullptr, false);
                    });
                }

                Move best = raw_ptrs[0]->run(search_board, lim, stop_flag, &raw_ptrs, true);
                stop_flag.store(true, std::memory_order_relaxed);
                for (auto& h : helpers) if (h.joinable()) h.join();

                std::lock_guard<std::mutex> lock(io_mutex);
                std::cout << "bestmove " << move_to_uci(best) << std::endl;
            });
        } else if (cmd == "stop") {
            join_search();
        } else if (cmd == "perft") {
            join_search();
            int d = 1; iss >> d;
            d = std::clamp(d, 0, 8);
            auto t0 = std::chrono::steady_clock::now();
            uint64_t n = perft(board, d);
            auto t1 = std::chrono::steady_clock::now();
            int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
            std::lock_guard<std::mutex> lock(io_mutex);
            std::cout << "perft " << d << ": " << n << " nodes (" << ms << " ms, "
                      << (n * 1000ULL / static_cast<uint64_t>(ms)) << " nps)" << std::endl;
        } else if (cmd == "bench") {
            join_search();
            int d = 8; iss >> d;
            run_bench(tt, d);
        } else if (cmd == "d") {
            std::lock_guard<std::mutex> lock(io_mutex);
            std::cout << "FEN: " << board.to_fen() << std::endl;
        } else if (cmd == "quit") {
            join_search();
            break;
        }
    }
    join_search();
}

} // namespace caelum

int main() {
    caelum::init_bitboards();
    caelum::zobrist::init();
    caelum::init_lmr();
    caelum::uci_loop();
    return 0;
}