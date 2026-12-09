/*
 * xrealtts - Offline Russian neural TTS combine for XREAL One Pro
 * Silero v5.6 RU (weight-only INT8, ~21.7 MiB) + mmap stress/yo dictionary (stress.bin)
 * Zero external ML runtimes; pure C99 + ARM64 NEON + pthreads.
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "silero.h"
#include "stress.h"

/* ---- CPU frequency boost on XREAL One Pro (restored on exit) ---- */
static char g_old_max[32] = "";
static char g_old_min[32] = "";
static int g_freq_changed = 0;

static void write_sysfs(const char *path, const char *val) {
    FILE *f = fopen(path, "w");
    if (f) { fputs(val, f); fclose(f); }
}

static void restore_freq(void) {
    if (!g_freq_changed) return;
    if (g_old_min[0]) write_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", g_old_min);
    if (g_old_max[0]) write_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", g_old_max);
    g_freq_changed = 0;
}

static void boost_freq(int mhz) {
    if (mhz <= 0) return;
    FILE *fmax = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "r");
    if (!fmax) return;
    if (!fgets(g_old_max, sizeof(g_old_max), fmax)) g_old_max[0] = 0;
    fclose(fmax);
    FILE *fmin = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", "r");
    if (fmin) {
        if (!fgets(g_old_min, sizeof(g_old_min), fmin)) g_old_min[0] = 0;
        fclose(fmin);
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%d000\n", mhz);
    write_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", buf);
    write_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", buf);
    g_freq_changed = 1;
    atexit(restore_freq);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double read_proc_mb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char line[256];
    size_t klen = strlen(key);
    double mb = 0.0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + klen, "%lu", &kb) == 1) mb = (double)kb / 1024.0;
            break;
        }
    }
    fclose(f);
    return mb;
}

/* Write 48 kHz WAV (mono s16le for --out, or stereo s32le for XREAL libaudio) */
static int write_wav_s16_mono(const char *path, const float *pcm, int nsamples) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data_bytes = (uint32_t)nsamples * 2u;
    uint32_t riff_size = 36u + data_bytes;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    uint32_t sr = 48000, br = sr * align, fmt_sz = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff_size, 4, 1, f);
    fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmt_sz, 4, 1, f);
    fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f);
    fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f);
    fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_bytes, 4, 1, f);
    int16_t *buf = (int16_t *)malloc((size_t)nsamples * sizeof(int16_t));
    for (int i = 0; i < nsamples; i++) {
        float v = pcm[i] * 32767.0f;
        if (v > 32767.0f) v = 32767.0f;
        if (v < -32768.0f) v = -32768.0f;
        buf[i] = (int16_t)v;
    }
    fwrite(buf, 2, (size_t)nsamples, f);
    free(buf);
    fclose(f);
    return 0;
}

/* Play 48 kHz mono float PCM via xreal_audiod mixer (/tmp/xreal-audiod-mix.sock,
 * raw stereo s32le 48 kHz) so game/video audio is never interrupted!
 * Falls back to NRAudioPlayWavFile if xreal_audiod is not running. */
static int play_via_audiod_mix(const float *pcm, int nsamples) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, "/tmp/xreal-audiod-mix.sock", sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    /* Stream in 1024-frame (21.3 ms) stereo s32le chunks */
    int32_t buf[2048];
    int pos = 0;
    while (pos < nsamples) {
        int n = nsamples - pos;
        if (n > 1024) n = 1024;
        for (int i = 0; i < n; i++) {
            float v = pcm[pos + i];
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            int32_t s = (int32_t)(v * 2147483000.0f);
            buf[i * 2 + 0] = s;
            buf[i * 2 + 1] = s;
        }
        const uint8_t *p = (const uint8_t *)buf;
        size_t left = (size_t)n * 8u;
        while (left > 0) {
            ssize_t w = write(fd, p, left);
            if (w <= 0) { close(fd); return -1; }
            p += w; left -= (size_t)w;
        }
        pos += n;
    }
    close(fd);
    return 0;
}

static int play_on_xreal_slot(const float *pcm, int nsamples, int slot) {
    if (play_via_audiod_mix(pcm, nsamples) == 0) return 0;
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "/tmp/xrealtts_play_%d.wav", slot & 1);
    if (write_wav_s16_mono(tmp, pcm, nsamples) != 0) return -1;
    void *lib = dlopen("libaudio.so", RTLD_LAZY);
    if (!lib) lib = dlopen("/usr/lib/libaudio.so", RTLD_LAZY);
    if (!lib) { fprintf(stderr, "[xrealtts] cannot dlopen libaudio.so\n"); unlink(tmp); return -1; }
    int (*play_wav)(const char *) = (int (*)(const char *))dlsym(lib, "NRAudioPlayWavFile");
    if (!play_wav) { fprintf(stderr, "[xrealtts] NRAudioPlayWavFile not found\n"); dlclose(lib); unlink(tmp); return -1; }
    int r = play_wav(tmp);
    int ms = (int)((double)nsamples / 48.0) + 120;
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
    unlink(tmp);
    dlclose(lib);
    return r;
}

/* Async background playback thread so chunk N plays while chunk N+1 synthesizes */
typedef struct {
    float *pcm;
    int nsamples;
    int slot;
} play_job_t;

static void *play_thread_fn(void *arg) {
    play_job_t *j = (play_job_t *)arg;
    play_on_xreal_slot(j->pcm, j->nsamples, j->slot);
    free(j->pcm);
    free(j);
    return NULL;
}

static int parse_voice(const char *v) {
    if (strcmp(v, "aidar") == 0) return 0;
    if (strcmp(v, "baya") == 0) return 1;
    if (strcmp(v, "kseniya") == 0) return 2;
    if (strcmp(v, "eugene") == 0) return 3;
    if (strcmp(v, "xenia") == 0) return 4;
    return 4;
}

static void usage(void) {
    fprintf(stderr,
        "xrealtts - Offline Russian neural TTS (Silero v5.6 Q8 + stress.bin)\n"
        "Usage: xrealtts [options] [text...]\n"
        "  --model=PATH     path to silero_v56_q8.bin (default /usrdata/opt/var/tts/silero_v56_q8.bin)\n"
        "  --stress=PATH    path to stress.bin (default /usrdata/opt/var/tts/stress.bin)\n"
        "  --voice=NAME     aidar|baya|kseniya|eugene|xenia (default xenia)\n"
        "  --threads=N      worker threads (default 4)\n"
        "  --speed=F        speech speed multiplier (default 1.0)\n"
        "  --freq=MHZ       CPU freq boost on glasses, 0=off (default 1272)\n"
        "  --out=FILE.wav   save 48 kHz mono 16-bit WAV\n"
        "  --play           play via XREAL libaudio.so\n"
        "  --no-stress      skip stress.bin dictionary (use input text directly)\n");
}

int main(int argc, char **argv) {
    const char *model_path  = "/usrdata/opt/var/tts/silero_v56_q8.bin";
    const char *stress_path = "/usrdata/opt/var/tts/stress.bin";
    const char *voice_name  = "xenia";
    const char *out_path    = NULL;
    int threads = 4, freq_mhz = 1272, do_play = 0, no_stress = 0;
    float speed = 0.95f;

    char text_buf[16384];
    size_t tpos = 0;
    text_buf[0] = 0;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--model=", 8) == 0) model_path = argv[i] + 8;
        else if (strncmp(argv[i], "--stress=", 9) == 0) stress_path = argv[i] + 9;
        else if (strncmp(argv[i], "--voice=", 8) == 0) voice_name = argv[i] + 8;
        else if (strncmp(argv[i], "--threads=", 10) == 0) threads = atoi(argv[i] + 10);
        else if (strncmp(argv[i], "--speed=", 8) == 0) speed = (float)atof(argv[i] + 8);
        else if (strncmp(argv[i], "--freq=", 7) == 0) freq_mhz = atoi(argv[i] + 7);
        else if (strncmp(argv[i], "--out=", 6) == 0) out_path = argv[i] + 6;
        else if (strcmp(argv[i], "--play") == 0) do_play = 1;
        else if (strcmp(argv[i], "--no-stress") == 0) no_stress = 1;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(); return 0; }
        else {
            if (tpos > 0 && tpos + 2 < sizeof(text_buf)) text_buf[tpos++] = ' ';
            size_t l = strlen(argv[i]);
            if (tpos + l + 1 < sizeof(text_buf)) { memcpy(text_buf + tpos, argv[i], l); tpos += l; text_buf[tpos] = 0; }
        }
    }

    if (tpos == 0) {
        size_t n = fread(text_buf, 1, sizeof(text_buf) - 1, stdin);
        text_buf[n] = 0;
    }
    if (text_buf[0] == 0) { usage(); return 1; }

    boost_freq(freq_mhz);

    double t0 = now_sec();
    silero_t silero;
    if (silero_open(&silero, model_path, threads) != 0) {
        fprintf(stderr, "[xrealtts] failed to open model: %s\n", model_path);
        return 1;
    }
    stress_dict_t sdict;
    memset(&sdict, 0, sizeof(sdict));
    if (!no_stress) {
        if (stress_path[0] && stress_open(&sdict, stress_path) != 0) {
            fprintf(stderr, "[xrealtts] warn: stress.bin not found (%s), using built-in neural accentor only\n", stress_path);
        }
        /* Attach built-in Silero neural accentor from silero_v56_q8.bin */
        for (uint32_t i = 0; i < silero.num_tensors; i++) {
            if (strcmp(silero.entries[i].name, "acc.meta") == 0) {
                const float *meta = (const float *)silero_get(&silero, "acc.meta").data;
                sdict.ng_count  = (uint32_t)meta[0];
                sdict.unk_id    = (uint32_t)meta[1];
                sdict.emb_scale = meta[2];
                sdict.ng_offs   = (const uint32_t *)silero_get(&silero, "acc.ng_offs").data;
                sdict.ng_data   = (const uint8_t *)silero_get(&silero, "acc.ng_data").data;
                sdict.emb_q8    = (const int8_t *)silero_get(&silero, "acc.emb_q8").data;
                for (int l = 0; l < 4; l++) {
                    char wn[16], bn[16];
                    snprintf(wn, sizeof(wn), "acc.w%d", l);
                    snprintf(bn, sizeof(bn), "acc.b%d", l);
                    sdict.w[l] = (const float *)silero_get(&silero, wn).data;
                    sdict.b[l] = (const float *)silero_get(&silero, bn).data;
                }
                break;
            }
        }
    }
    double t_load = now_sec() - t0;

    /* Group sentences into natural chunks up to ~240 bytes (keeps O(T^2) decoder fast & RAM ~35MB
     * while preserving prosody and punctuation pauses; streams --play while next chunk synthesizes). */
    float *all_pcm = NULL;
    int total_samples = 0;
    int spk = parse_voice(voice_name);
    pthread_t play_th;
    int play_active = 0, play_slot = 0;

    double t_synth0 = now_sec();
    const char *p = text_buf;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        const char *start = p;
        const char *last_sent_end = NULL;
        const char *last_space = NULL;
        while (*p) {
            char c = *p;
            p++;
            if (c == '\n') { last_sent_end = p; break; }
            if ((c == '.' || c == '!' || c == '?') && (*p == ' ' || *p == '\n' || *p == 0)) {
                last_sent_end = p;
                if ((size_t)(p - start) >= 180) break;
            }
            if (c == ' ') last_space = p;
            if ((size_t)(p - start) >= 280) {
                if (last_sent_end) p = last_sent_end;
                else if (last_space) p = last_space;
                break;
            }
        }
        const char *end = p;
        char chunk[512];
        size_t clen = (size_t)(end - start);
        if (clen >= sizeof(chunk)) clen = sizeof(chunk) - 1;
        memcpy(chunk, start, clen); chunk[clen] = 0;

        char norm[1024];
        if (no_stress) {
            snprintf(norm, sizeof(norm), "%s", chunk);
        } else {
            normalize_and_stress(&sdict, chunk, norm, sizeof(norm));
        }
        int32_t ids[1024];
        int nids = silero_tokenize(norm, ids, 1024);
        if (nids <= 2) continue;

        fprintf(stderr, "[xrealtts] text: %s\n", norm);
        float *pcm = NULL;
        int ns = silero_synthesize(&silero, ids, nids, spk, speed, &pcm);
        if (ns > 0 && pcm) {
            if (out_path) {
                int pause = (total_samples > 0) ? (48000 * 42 / 100) : 0; /* 420 ms between chunks */
                all_pcm = (float *)realloc(all_pcm, (size_t)(total_samples + pause + ns) * sizeof(float));
                if (pause > 0) memset(all_pcm + total_samples, 0, (size_t)pause * sizeof(float));
                memcpy(all_pcm + total_samples + pause, pcm, (size_t)ns * sizeof(float));
                total_samples += pause + ns;
            } else {
                total_samples += ns;
            }
            if (do_play) {
                if (play_active) { pthread_join(play_th, NULL); play_active = 0; }
                play_job_t *job = (play_job_t *)malloc(sizeof(*job));
                job->pcm = pcm; job->nsamples = ns; job->slot = play_slot++;
                pthread_create(&play_th, NULL, play_thread_fn, job);
                play_active = 1;
            } else {
                free(pcm);
            }
        }
    }
    double t_synth = now_sec() - t_synth0;
    if (play_active) pthread_join(play_th, NULL);
    double audio_sec = (double)total_samples / 48000.0;
    double rtf = (audio_sec > 0.0) ? (t_synth / audio_sec) : 0.0;
    double rss = read_proc_mb("VmRSS:");
    double hwm = read_proc_mb("VmHWM:");

    fprintf(stderr, "[xrealtts] load=%.3fs synth=%.3fs audio=%.2fs RTF=%.3f threads=%d rss=%.1fMB hwm=%.1fMB (dp=%.2fs enc=%.2fs dec=%.2fs voc=%.2fs head=%.2fs)\n",
            t_load, t_synth, audio_sec, rtf, threads, rss, hwm,
            silero.prof_dp, silero.prof_enc, silero.prof_dec, silero.prof_voc, silero.prof_head);

    if (out_path && total_samples > 0) {
        if (write_wav_s16_mono(out_path, all_pcm, total_samples) == 0) {
            fprintf(stderr, "[xrealtts] wrote %s\n", out_path);
        }
    }

    free(all_pcm);
    stress_close(&sdict);
    silero_close(&silero);
    return 0;
}
