/* lvasr: tinyasr speech recognition server for the Home Assistant "local_voice" integration.
 *
 * Loads the model once, then answers requests over stdin/stdout:
 *   startup:  prints "READY <langs>\n" (comma-separated model languages) or "ERR <reason>\n" and exits 1.
 *   request:  "ASR <langs> <beam> <nbytes>\n" followed by <nbytes> of s16le mono 16 kHz PCM.
 *             <langs> is one code ("ru") or a comma list ("ru,en,uk") the model picks from.
 *   reply:    "OK <text>\n" (one line, may be empty after "OK ") or "ERR <reason>\n".
 * Logs go to stderr. Exits on EOF.
 *
 * usage: lvasr --model=FILE.tzf --vad=silero_vad.onnx [--threads=N]
 * GPL-3.0-or-later (links tinyasr). */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tinyasr.h"

#define MAX_BYTES (16000 * 2 * 120) /* 2 minutes of audio */
#define TEXT_CAP 65536

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static const uint8_t *map_file(const char *path, size_t *len) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0) return NULL;
    if (fstat(fd, &st) || st.st_size == 0) { close(fd); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *len = (size_t)st.st_size;
    return p;
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Scale the 99.9th percentile of |x| to 0.5: microphones and satellites deliver very different levels. */
static void normalize(float *x, size_t n) {
    if (n < 1600) return;
    float *tmp = malloc(n * sizeof *tmp);
    if (!tmp) return;
    for (size_t i = 0; i < n; i++) tmp[i] = fabsf(x[i]);
    qsort(tmp, n, sizeof *tmp, cmp_float);
    float ref = tmp[(size_t)(n * 0.999)], gain = ref > 1e-7f ? 0.5f / ref : 1.0f;
    free(tmp);
    for (size_t i = 0; i < n; i++) {
        float v = x[i] * gain;
        x[i] = v > 1 ? 1 : v < -1 ? -1 : v;
    }
}

static void put_utf8(char *out, size_t *n, size_t cap, unsigned cp) {
    if (*n + 4 >= cap) return;
    if (cp < 0x80) out[(*n)++] = (char)cp;
    else if (cp < 0x800) { out[(*n)++] = (char)(0xc0 | cp >> 6); out[(*n)++] = (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) {
        out[(*n)++] = (char)(0xe0 | cp >> 12);
        out[(*n)++] = (char)(0x80 | (cp >> 6 & 63));
        out[(*n)++] = (char)(0x80 | (cp & 63));
    } else {
        out[(*n)++] = (char)(0xf0 | cp >> 18);
        out[(*n)++] = (char)(0x80 | (cp >> 12 & 63));
        out[(*n)++] = (char)(0x80 | (cp >> 6 & 63));
        out[(*n)++] = (char)(0x80 | (cp & 63));
    }
}

static unsigned hex4(const char *p) {
    char h[5] = {p[0], p[1], p[2], p[3], 0};
    return (unsigned)strtoul(h, NULL, 16);
}

/* Append the "text" fields of a tinyasr word array (JSON) to out, separated by single spaces. */
static void append_words(const char *js, char *out, size_t cap) {
    const char *p = js;
    while ((p = strstr(p, "\"text\":\""))) {
        p += 8;
        size_t n = strlen(out);
        if (n && n + 1 < cap && out[n - 1] != ' ') out[n++] = ' ';
        while (*p && *p != '"' && n + 5 < cap) {
            if (*p == '\\' && p[1]) {
                p++;
                if (*p == 'n' || *p == 'r' || *p == 't') out[n++] = ' ';
                else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                    unsigned cp = hex4(p + 1);
                    p += 4;
                    if (cp >= 0xd800 && cp < 0xdc00 && p[1] == '\\' && p[2] == 'u') {
                        unsigned lo = hex4(p + 3);
                        if (lo >= 0xdc00 && lo < 0xe000) { cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00); p += 6; }
                    }
                    put_utf8(out, &n, cap, cp);
                } else out[n++] = *p;
                p++;
            } else out[n++] = *p++;
        }
        out[n] = 0;
    }
}

static int read_full(void *buf, size_t n) {
    uint8_t *p = buf;
    while (n) {
        ssize_t r = read(0, p, n);
        if (r <= 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int read_line(char *buf, size_t cap) {
    size_t n = 0;
    while (n + 1 < cap) {
        char c;
        ssize_t r = read(0, &c, 1);
        if (r <= 0) return -1;
        if (c == '\n') break;
        buf[n++] = c;
    }
    buf[n] = 0;
    return 0;
}

int main(int argc, char **argv) {
    const char *model = NULL, *vad = NULL;
    int threads = 4;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--model=", 8)) model = argv[i] + 8;
        else if (!strncmp(argv[i], "--vad=", 6)) vad = argv[i] + 6;
        else if (!strncmp(argv[i], "--threads=", 10)) threads = atoi(argv[i] + 10);
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!model || !vad) { printf("ERR usage: lvasr --model=FILE.tzf --vad=FILE.onnx [--threads=N]\n"); return 1; }
    if (threads < 1) threads = 1;
    if (threads > 16) threads = 16;

    size_t na = 0, nv = 0;
    const uint8_t *a = map_file(model, &na), *v = map_file(vad, &nv);
    if (!a || !v) { printf("ERR cannot read %s\n", !a ? model : vad); return 1; }
    char err[256] = "";
    double t0 = now();
    tinyasr_models *m = tinyasr_load(a, na, v, nv, err, sizeof err);
    munmap((void *)a, na); /* tinyasr_load copies the model */
    munmap((void *)v, nv);
    if (!m) { printf("ERR model: %s\n", err); return 1; }
    tinyasr_set_threads(m, (uint32_t)threads);
    fprintf(stderr, "[lvasr] model loaded in %.2fs, threads=%d\n", now() - t0, threads);

    char langs[512] = "";
    for (uint32_t i = 0; i < tinyasr_lang_count(m); i++) {
        if (i) strncat(langs, ",", sizeof langs - strlen(langs) - 1);
        strncat(langs, tinyasr_lang(m, i), sizeof langs - strlen(langs) - 1);
    }
    printf("READY %s\n", langs);

    static char text[TEXT_CAP];
    char line[256], lang[128];
    for (;;) {
        if (read_line(line, sizeof line)) break;
        unsigned beam = 0;
        unsigned long nbytes = 0;
        if (sscanf(line, "ASR %127s %u %lu", lang, &beam, &nbytes) != 3) { printf("ERR bad request\n"); break; }
        if (nbytes > MAX_BYTES || nbytes % 2) { printf("ERR bad length\n"); break; }
        if (beam < 1) beam = 1;
        if (beam > 8) beam = 8;
        int16_t *pcm = malloc(nbytes ? nbytes : 2);
        float *f = malloc((nbytes / 2 + 1) * sizeof *f);
        if (!pcm || !f) { printf("ERR out of memory\n"); break; }
        if (read_full(pcm, nbytes)) { free(pcm); free(f); break; }
        size_t ns = nbytes / 2;
        for (size_t i = 0; i < ns; i++) f[i] = pcm[i] / 32768.f;
        free(pcm);
        text[0] = 0;
        if (ns > 3200) { /* under 0.2 s there is nothing to recognize */
            normalize(f, ns);
            double ts = now();
            tinyasr_file *fl = tinyasr_file_new(m, f, ns, lang, beam);
            if (!fl) {
                free(f);
                printf("ERR cannot start recognition (language %s?)\n", lang);
                continue;
            }
            const char *js;
            while ((js = tinyasr_file_next(fl))) append_words(js, text, sizeof text);
            tinyasr_file_free(fl);
            double dur = ns / 16000.0, dt = now() - ts;
            fprintf(stderr, "[lvasr] %s beam=%u audio=%.2fs asr=%.2fs RTF=%.3f\n", lang, beam, dur, dt, dt / dur);
        }
        free(f);
        printf("OK %s\n", text);
    }
    tinyasr_free(m);
    return 0;
}
