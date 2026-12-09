/*
 * stress.h - Fast mmap Russian stress & yo dictionary (RVSB stress.bin)
 * + Russian number/punctuation normalizer for Silero v5.6 TTS.
 *
 * Uses stress.bin from ruvoice-tts:
 *   Table 0: exceptions (19,660 words -> stressed char indices)
 *   Table 3: phrases (1,474 homograph context phrases)
 *   Table 5: yo (131,920 words -> safe е -> ё restoration)
 * Zero heap parsing on startup; O(log N) binary search over mmap'd pages.
 */
#ifndef XREALTTS_STRESS_H
#define XREALTTS_STRESS_H

#include <ctype.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* Forward declaration for neural_accent_vowel */
static int utf8_encode(uint32_t cp, char *out);

typedef struct {
    const uint8_t *base;
    uint32_t n;
    const uint32_t *offs;
    const uint8_t *data;
} rvsb_table_t;

/* Forward declaration for neural_accent_vowel */
static int utf8_encode(uint32_t cp, char *out);

typedef struct {
    void *map;
    size_t size;
    rvsb_table_t tbl[6]; /* 0:exceptions, 1:homodict, 2:bert, 3:phrases, 4:gram, 5:yo */
    /* Optional built-in Silero neural accentor (loaded from silero_v56_q8.bin) */
    uint32_t ng_count;
    uint32_t unk_id;
    float emb_scale;
    const uint32_t *ng_offs;
    const uint8_t *ng_data;
    const int8_t *emb_q8;
    const float *w[4];
    const float *b[4];
} stress_dict_t;

static int acc_find_ngram(const stress_dict_t *d, const char *key, size_t klen) {
    uint32_t lo = 0, hi = d->ng_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        uint32_t o0 = d->ng_offs[mid], o1 = d->ng_offs[mid + 1];
        size_t rklen = (size_t)(o1 - o0);
        const uint8_t *rk = d->ng_data + o0;
        size_t mlen = klen < rklen ? klen : rklen;
        int cmp = memcmp(key, rk, mlen);
        if (cmp == 0) cmp = (klen < rklen) ? -1 : (klen > rklen ? 1 : 0);
        if (cmp == 0) return (int)mid;
        if (cmp < 0) hi = mid; else lo = mid + 1;
    }
    return -1;
}

/* Predict 0-based stressed vowel index using Silero's FastText EmbeddingBag + 4-layer MLP. */
static int neural_accent_vowel(const stress_dict_t *d, const uint32_t *low, int ncp) {
    if (!d || !d->ng_offs || d->ng_count == 0) return -1;
    /* Build "<word>" as codepoints & UTF-8 byte offsets */
    char buf[512];
    int boff[132];
    int m = 0, bpos = 0;
    boff[m++] = 0; buf[bpos++] = '<';
    for (int i = 0; i < ncp && m < 129 && bpos < 504; i++) {
        boff[m++] = bpos;
        bpos += utf8_encode(low[i], buf + bpos);
    }
    boff[m++] = bpos; buf[bpos++] = '>';
    boff[m] = bpos;
    int total_chars = m; /* ncp + 2 */

    float emb[16];
    memset(emb, 0, sizeof(emb));
    int hits = 0;
    for (int i = 0; i < total_chars; i++) {
        for (int j = i + 1; j <= total_chars; j++) {
            int idx = acc_find_ngram(d, buf + boff[i], (size_t)(boff[j] - boff[i]));
            if (idx >= 0) {
                const int8_t *row = d->emb_q8 + (size_t)idx * 16;
                for (int k = 0; k < 16; k++) emb[k] += (float)row[k];
                hits++;
            }
        }
    }
    if (hits == 0) {
        const int8_t *row = d->emb_q8 + (size_t)d->unk_id * 16;
        for (int k = 0; k < 16; k++) emb[k] = (float)row[k];
        hits = 1;
    }
    float sc = d->emb_scale / (float)hits;
    for (int k = 0; k < 16; k++) emb[k] *= sc;

    /* 4-layer MLP: 16 -> 64 -> 128 -> 64 -> 10 (ReLU on hidden layers) */
    static const int dims[5] = { 16, 64, 128, 64, 10 };
    float a[128], b[128];
    memcpy(a, emb, 16 * sizeof(float));
    for (int l = 0; l < 4; l++) {
        int in_d = dims[l], out_d = dims[l + 1];
        const float *W = d->w[l], *B = d->b[l];
        for (int o = 0; o < out_d; o++) {
            float sum = B[o];
            const float *wr = W + (size_t)o * in_d;
            for (int k = 0; k < in_d; k++) sum += wr[k] * a[k];
            if (l < 3 && sum < 0.0f) sum = 0.0f;
            b[o] = sum;
        }
        memcpy(a, b, (size_t)out_d * sizeof(float));
    }
    int best = 0;
    for (int o = 1; o < 10; o++) if (a[o] > a[best]) best = o;
    return best;
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static int stress_open(stress_dict_t *d, const char *path) {
    memset(d, 0, sizeof(*d));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 16) { close(fd); return -1; }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    const uint8_t *b = (const uint8_t *)m;
    if (rd_u32(b) != 0x52565342u) { munmap(m, (size_t)st.st_size); return -1; }
    uint32_t hlen = rd_u32(b + 4);
    size_t off = 8 + hlen;
    for (int t = 0; t < 6; t++) {
        off = (off + 3u) & ~3u;
        if (off + 8 > (size_t)st.st_size) { munmap(m, (size_t)st.st_size); return -1; }
        uint32_t n = rd_u32(b + off);
        const uint32_t *offs = (const uint32_t *)(b + off + 4);
        size_t data_off = off + 4 + 4u * (n + 1u);
        if (data_off > (size_t)st.st_size) { munmap(m, (size_t)st.st_size); return -1; }
        d->tbl[t].base = b;
        d->tbl[t].n = n;
        d->tbl[t].offs = offs;
        d->tbl[t].data = b + data_off;
        off = data_off + offs[n];
    }
    d->map = m;
    d->size = (size_t)st.st_size;
    return 0;
}

static void stress_close(stress_dict_t *d) {
    if (d->map) munmap(d->map, d->size);
    memset(d, 0, sizeof(*d));
}

/* Binary search by unsigned UTF-8 bytes; returns pointer to value and sets *vlen. */
static const uint8_t *rvsb_find(const rvsb_table_t *t, const char *key, size_t klen, size_t *vlen) {
    if (!t->data || t->n == 0) return NULL;
    uint32_t lo = 0, hi = t->n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        uint32_t o0 = t->offs[mid], o1 = t->offs[mid + 1];
        const uint8_t *rec = t->data + o0;
        uint16_t rklen = rd_u16(rec);
        const uint8_t *rk = rec + 2;
        size_t mlen = klen < rklen ? klen : rklen;
        int cmp = memcmp(key, rk, mlen);
        if (cmp == 0) cmp = (klen < rklen) ? -1 : (klen > rklen ? 1 : 0);
        if (cmp == 0) {
            *vlen = (o1 - o0) - 2u - rklen;
            return rk + rklen;
        }
        if (cmp < 0) hi = mid; else lo = mid + 1;
    }
    return NULL;
}

/* UTF-8 helpers for Cyrillic */
static int utf8_decode(const char *s, uint32_t *cp) {
    const uint8_t *u = (const uint8_t *)s;
    if (u[0] < 0x80) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0) == 0xC0 && u[1]) { *cp = ((uint32_t)(u[0] & 0x1F) << 6) | (u[1] & 0x3F); return 2; }
    if ((u[0] & 0xF0) == 0xE0 && u[1] && u[2]) {
        *cp = ((uint32_t)(u[0] & 0x0F) << 12) | ((uint32_t)(u[1] & 0x3F) << 6) | (u[2] & 0x3F); return 3;
    }
    if ((u[0] & 0xF8) == 0xF0 && u[1] && u[2] && u[3]) {
        *cp = ((uint32_t)(u[0] & 0x07) << 18) | ((uint32_t)(u[1] & 0x3F) << 12) | ((uint32_t)(u[2] & 0x3F) << 6) | (u[3] & 0x3F); return 4;
    }
    *cp = u[0]; return 1;
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[2] = (char)(0x80 | (cp & 0x3F)); return 3;
    }
    return 0;
}

static uint32_t ru_tolower(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0x0410 && cp <= 0x042F) return cp + 0x20; /* А..Я -> а..я */
    if (cp == 0x0401) return 0x0451; /* Ё -> ё */
    return cp;
}

static int is_ru_letter(uint32_t cp) {
    return (cp >= 0x0410 && cp <= 0x044F) || cp == 0x0401 || cp == 0x0451;
}

static int is_ru_vowel(uint32_t cp) {
    cp = ru_tolower(cp);
    return cp == 0x0430 || cp == 0x0435 || cp == 0x0451 || cp == 0x0438 || cp == 0x043E ||
           cp == 0x0443 || cp == 0x044B || cp == 0x044D || cp == 0x044E || cp == 0x044F;
}

/* Simple Russian integer-to-words (0..999,999,999) for LLM output */
static void append_str(char *dst, size_t *pos, size_t cap, const char *s) {
    size_t l = strlen(s);
    if (*pos + l + 1 < cap) { memcpy(dst + *pos, s, l); *pos += l; dst[*pos] = 0; }
}

static void ru_num_under1000(uint32_t n, int fem, char *dst, size_t *pos, size_t cap) {
    static const char *h[] = {"","ст+о","дв+ести","тр+иста","чет+ыреста","пятьс+от","шестьс+от","семьс+от","восемьс+от","девятьс+от"};
    static const char *t[] = {"","","дв+адцать","тр+идцать","с+орок","пятьдес+ят","шестьдес+ят","с+емьдесят","в+осемьдесят","девян+осто"};
    static const char *te[] = {"д+есять","од+иннадцать","двен+адцать","трин+адцать","чет+ырнадцать","пятн+адцать","шестн+адцать","семн+адцать","восемн+адцать","девятн+адцать"};
    static const char *om[] = {"","од+ин","дв+а","тр+и","чет+ыре","п+ять","ш+есть","с+емь","в+осемь","д+евять"};
    static const char *of[] = {"","одн+а","дв+е","тр+и","чет+ыре","п+ять","ш+есть","с+емь","в+осемь","д+евять"};
    if (n >= 100) { append_str(dst, pos, cap, h[n / 100]); n %= 100; if (n) append_str(dst, pos, cap, " "); }
    if (n >= 20) { append_str(dst, pos, cap, t[n / 10]); n %= 10; if (n) append_str(dst, pos, cap, " "); }
    if (n >= 10) { append_str(dst, pos, cap, te[n - 10]); return; }
    if (n > 0) append_str(dst, pos, cap, fem ? of[n] : om[n]);
}

static void ru_number(uint64_t n, char *dst, size_t *pos, size_t cap) {
    if (n == 0) { append_str(dst, pos, cap, "н+оль"); return; }
    if (n >= 1000000) {
        uint32_t m = (uint32_t)(n / 1000000); n %= 1000000;
        ru_num_under1000(m, 0, dst, pos, cap);
        uint32_t m10 = m % 10, m100 = m % 100;
        append_str(dst, pos, cap, (m10 == 1 && m100 != 11) ? " милли+он" : (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) ? " милли+она" : " милли+онов");
        if (n) append_str(dst, pos, cap, " ");
    }
    if (n >= 1000) {
        uint32_t k = (uint32_t)(n / 1000); n %= 1000;
        ru_num_under1000(k, 1, dst, pos, cap);
        uint32_t k10 = k % 10, k100 = k % 100;
        append_str(dst, pos, cap, (k10 == 1 && k100 != 11) ? " т+ысяча" : (k10 >= 2 && k10 <= 4 && (k100 < 12 || k100 > 14)) ? " т+ысячи" : " т+ысяч");
        if (n) append_str(dst, pos, cap, " ");
    }
    if (n > 0) ru_num_under1000((uint32_t)n, 0, dst, pos, cap);
}

/* Apply yo + exceptions stress to a single Russian word (without existing '+'). */
static void process_word(const stress_dict_t *dict, const char *word, size_t wlen,
                         char *out, size_t *opos, size_t ocap) {
    /* Decode to codepoints, keep both original and lowercase */
    uint32_t orig[128], low[128];
    int ncp = 0, has_plus = 0, has_yo = 0;
    size_t i = 0;
    while (i < wlen && ncp < 126) {
        uint32_t cp;
        int step = utf8_decode(word + i, &cp);
        if (cp == '+') { has_plus = 1; }
        if (cp == 0x0451 || cp == 0x0401) has_yo = 1;
        orig[ncp] = cp;
        low[ncp] = ru_tolower(cp);
        ncp++;
        i += (size_t)step;
    }
    if (!dict || (!dict->map && !dict->ng_offs) || has_plus) {
        for (int k = 0; k < ncp; k++) {
            char tmp[8]; int l = utf8_encode(low[k], tmp); tmp[l] = 0;
            append_str(out, opos, ocap, tmp);
        }
        return;
    }

    /* Build lowercase UTF-8 key */
    char lkey[256]; size_t lpos = 0;
    for (int k = 0; k < ncp; k++) lpos += (size_t)utf8_encode(low[k], lkey + lpos);
    lkey[lpos] = 0;

    /* 1. Safe yo restoration (table 5 from stress.bin) */
    if (!has_yo && dict->map) {
        size_t vlen = 0;
        const uint8_t *v = rvsb_find(&dict->tbl[5], lkey, lpos, &vlen);
        if (!v && orig[0] != low[0]) {
            char ckey[256]; size_t cpos = 0;
            for (int k = 0; k < ncp; k++) cpos += (size_t)utf8_encode(orig[k], ckey + cpos);
            ckey[cpos] = 0;
            v = rvsb_find(&dict->tbl[5], ckey, cpos, &vlen);
        }
        if (v && vlen >= 2) {
            uint8_t allow_cap = v[0], cnt = v[1];
            int is_cap = (orig[0] != low[0]);
            if (!is_cap || allow_cap) {
                for (uint8_t j = 0; j < cnt && (size_t)(2 + j) < vlen; j++) {
                    uint8_t idx = v[2 + j];
                    if (idx < ncp && low[idx] == 0x0435 /* е */) {
                        low[idx] = 0x0451; /* ё */
                        has_yo = 1;
                    }
                }
            }
        }
    }

    /* 2. Collect vowel positions */
    int vpos[32], nv = 0;
    int yo_pos = -1;
    for (int k = 0; k < ncp && nv < 32; k++) {
        if (low[k] == 0x0451) yo_pos = k;
        if (is_ru_vowel(low[k])) vpos[nv++] = k;
    }

    /* 3. Determine stressed vowel: ё -> exceptions dict -> Silero neural accentor */
    int stress_pos = -1;
    if (yo_pos >= 0) {
        stress_pos = yo_pos;
    } else if (nv == 1) {
        stress_pos = vpos[0];
    } else if (nv >= 2) {
        if (dict->map) {
            size_t vlen = 0;
            const uint8_t *v = rvsb_find(&dict->tbl[0], lkey, lpos, &vlen);
            if (v && vlen >= 4) {
                int32_t p0 = (int32_t)rd_u32(v);
                if (p0 >= 0 && p0 < ncp && is_ru_vowel(low[p0])) stress_pos = p0;
            }
        }
        if (stress_pos < 0 && dict->ng_offs) {
            int cls = neural_accent_vowel(dict, low, ncp);
            if (cls >= 0 && cls < nv) stress_pos = vpos[cls];
        }
    }

    for (int k = 0; k < ncp; k++) {
        if (k == stress_pos) append_str(out, opos, ocap, "+");
        char tmp[8]; int l = utf8_encode(low[k], tmp); tmp[l] = 0;
        append_str(out, opos, ocap, tmp);
    }
}

/* Normalize Russian text + expand numbers + apply stress.bin -> Silero input string. */
static void normalize_and_stress(const stress_dict_t *dict, const char *in, char *out, size_t ocap) {
    size_t opos = 0;
    out[0] = 0;
    const char *p = in;
    while (*p) {
        uint32_t cp;
        int step = utf8_decode(p, &cp);

        /* Numbers */
        if (cp >= '0' && cp <= '9') {
            uint64_t val = 0;
            int digs = 0;
            while (*p >= '0' && *p <= '9' && digs < 9) {
                val = val * 10 + (uint64_t)(*p - '0');
                p++; digs++;
            }
            ru_number(val, out, &opos, ocap);
            if (*p == '%') { append_str(out, &opos, ocap, " проц+ент"); p++; }
            continue;
        }

        /* Cyrillic word (including explicit '+' stress markers) */
        if (is_ru_letter(cp) || cp == '+') {
            const char *wstart = p;
            while (*p) {
                uint32_t wcp;
                int ws = utf8_decode(p, &wcp);
                if (is_ru_letter(wcp) || wcp == '+') p += ws;
                else break;
            }
            process_word(dict, wstart, (size_t)(p - wstart), out, &opos, ocap);
            continue;
        }

        /* Punctuation & whitespace */
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            if (opos > 0 && out[opos - 1] != ' ') append_str(out, &opos, ocap, " ");
        } else if (cp == '!' || cp == ',' || cp == '.' || cp == ':' || cp == ';' || cp == '?' || cp == 0x2026) {
            char tmp[8]; int l = utf8_encode(cp, tmp); tmp[l] = 0;
            append_str(out, &opos, ocap, tmp);
        } else if (cp == '-' || cp == 0x2013 || cp == 0x2014) {
            if (opos > 0 && out[opos - 1] != ' ') append_str(out, &opos, ocap, " ");
        }
        p += step;
    }
    /* Trim trailing spaces and ensure terminal punctuation for Silero v5.6 */
    while (opos > 0 && out[opos - 1] == ' ') out[--opos] = 0;
    if (opos > 0) {
        char last = out[opos - 1];
        if (last != '.' && last != '!' && last != '?' && last != ':' && last != ';') {
            append_str(out, &opos, ocap, ".");
        }
    }
}

/* Convert normalized UTF-8 string into Silero v5.6 symbol IDs: |<text>~ */
static int silero_tokenize(const char *text, int32_t *ids, int max_ids) {
    /* Exact v5_6_ru alphabet (47 symbols) */
    static const uint32_t SYM[47] = {
        '_','~','|','!','+',',','-','.',':',';','?',
        0x0430,0x0431,0x0432,0x0433,0x0434,0x0435,0x0436,0x0437,0x0438,0x0439,
        0x043A,0x043B,0x043C,0x043D,0x043E,0x043F,0x0440,0x0441,0x0442,0x0443,
        0x0444,0x0445,0x0446,0x0447,0x0448,0x0449,0x044A,0x044B,0x044C,0x044D,
        0x044E,0x044F,0x0451,0x2013,0x2026,' '
    };
    int n = 0;
    if (n < max_ids) ids[n++] = 2; /* sos '|' */
    const char *p = text;
    while (*p && n < max_ids - 1) {
        uint32_t cp;
        int step = utf8_decode(p, &cp);
        cp = ru_tolower(cp);
        for (int i = 0; i < 47; i++) {
            if (SYM[i] == cp) { ids[n++] = i; break; }
        }
        p += step;
    }
    if (n < max_ids) ids[n++] = 1; /* eos '~' */
    return n;
}

#endif /* XREALTTS_STRESS_H */
