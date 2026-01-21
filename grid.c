#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define NUM_CHANNELS   32       // <- ANPASSEN, falls dein EMG mehr/weniger Kanäle hat
#define MAX_SAMPLES    100000   // maximale Anzahl Zeitpunkte
#define WINDOW_SIZE    200      // Samples pro Fenster (z.B. 200 Samples ~ 200 ms bei 1 kHz)
#define CSV_PATH       "datasets/training_emg.csv"
#define GRID_X 8
#define GRID_Y 8
// ------------------------------------------------------------
// Datentypen
// ------------------------------------------------------------
typedef struct {
    int    num_samples;
    double data[NUM_CHANNELS][MAX_SAMPLES]; // data[ch][t]
} EMGData;

typedef struct {
    double rms[NUM_CHANNELS];   // ein RMS-Wert pro Kanal
} EMGWindowFeatures;

// ------------------------------------------------------------
// Hilfsfunktionen
// ------------------------------------------------------------

// Einfacher CSV-Parser: erwartet NUM_CHANNELS Werte pro Zeile, getrennt durch Komma.
bool load_emg_csv(const char *path, EMGData *emg) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror("Fehler beim Öffnen der EMG-CSV");
        return false;
    }

    char line[4096];
    int sample_idx = 0;

    while (fgets(line, sizeof(line), f) != NULL) {
        if (sample_idx >= MAX_SAMPLES) {
            fprintf(stderr, "Warnung: MAX_SAMPLES erreicht, Rest wird ignoriert.\n");
            break;
        }

        char *ptr = strtok(line, ",;\t\r\n");
        int ch = 0;
        while (ptr && ch < NUM_CHANNELS) {
            emg->data[ch][sample_idx] = atof(ptr);
            ch++;
            ptr = strtok(NULL, ",;\t\r\n");
        }

        // Optional: wenn eine Zeile weniger Kanäle hat als erwartet:
        if (ch != NUM_CHANNELS) {
            fprintf(stderr, "Warnung: Zeile %d hat nur %d Spalten (erwartet %d)\n",
                    sample_idx, ch, NUM_CHANNELS);
        }

        sample_idx++;
    }

    fclose(f);
    emg->num_samples = sample_idx;
    printf("EMG geladen: %d Samples, %d Kanäle\n", emg->num_samples, NUM_CHANNELS);
    return true;
}


uint64_t grid_to_hv(double grid[GRID_Y][GRID_X]) {
    uint64_t hv = 0ULL;
    int bit_index = 0;
    const double thr = 0.5;  // weil deine grid-Werte 0.0 oder 1.0 sind

    for (int row = 0; row < GRID_Y; row++) {
        for (int col = 0; col < GRID_X; col++) {
            if (grid[row][col] > thr && bit_index < 64) {
                hv |= (1ULL << bit_index);
            }
            bit_index++;
        }
    }
    return hv;
}

void print_hv(uint64_t hv) {
    printf("HV bits (63..0):\n  ");
    for (int i = 63; i >= 0; i--) {
        int bit = (hv >> i) & 1U;
        printf("%d", bit);
        if (i % 8 == 0) printf(" ");
    }
    printf("\n\n");
}

// RMS-Features für ein Fenster [start, start+WINDOW_SIZE) berechnen
void compute_window_rms(const EMGData *emg, int start_idx, EMGWindowFeatures *feat) {
    for (int ch = 0; ch < NUM_CHANNELS; ch++) {
        double sum_sq = 0.0;
        for (int t = 0; t < WINDOW_SIZE; t++) {
            double v = emg->data[ch][start_idx + t];
            sum_sq += v * v;
        }
        feat->rms[ch] = sqrt(sum_sq / (double)WINDOW_SIZE);
    }
}

// LIF-Encoder: Features -> Spike-Vektor
// Ein LIF pro Kanal, 1 Zeitschritt pro Fenster
void lif_encode_window(const EMGWindowFeatures *feat,
                       double V[NUM_CHANNELS],
                       int    spikes[NUM_CHANNELS])
{
    (void)V; // V wird hier nicht verwendet, nur um Compiler-Warnung zu vermeiden

    const double theta = 0.45;  // Schwelle (an RMS angepasst!)

    for (int ch = 0; ch < NUM_CHANNELS; ch++) {
        double inp = feat->rms[ch];

        if (inp > theta) {
            spikes[ch] = 1;
        } else {
            spikes[ch] = 0;
        }
    }
}


// Debug-Ausgabe: Features
void print_features(int window_idx, const EMGWindowFeatures *feat) {
    printf("Fenster %d - RMS Features:\n", window_idx);
    for (int ch = 0; ch < NUM_CHANNELS; ch++) {
        printf("  ch%02d: %8.4f\n", ch, feat->rms[ch]);
    }
}

// Debug-Ausgabe: Spikes
void print_spikes(int window_idx, const int spikes[NUM_CHANNELS]) {
    printf("Fenster %d - Spikes:\n  ", window_idx);
    for (int ch = 0; ch < NUM_CHANNELS; ch++) {
        printf("%d ", spikes[ch]);
    }
    printf("\n\n");
}

void print_grid(const char *label, double grid[GRID_Y][GRID_X]) {
    printf("%s:\n", label);
    for (int row = 0; row < GRID_Y; row++) {
        for (int col = 0; col < GRID_X; col++) {
            printf("%4.1f ", grid[row][col]);  // 0.0 oder 1.0
        }
        printf("\n");
    }
    printf("\n");
}

void spikes32_to_grid8x8(const int spikes[NUM_CHANNELS],
                         double grid[GRID_Y][GRID_X])
{
    // Erst alles auf 0 setzen
    for (int row = 0; row < GRID_Y; row++) {
        for (int col = 0; col < GRID_X; col++) {
            grid[row][col] = 0.0;
        }
    }

    // 32 Kanäle -> 4 Zeilen á 8 Spalten
    for (int ch = 0; ch < NUM_CHANNELS; ch++) {
        int row = ch / GRID_X;   // 0..3 bei 32 Kanälen
        int col = ch % GRID_X;   // 0..7

        if (row < GRID_Y) {
            grid[row][col] = (double)spikes[ch]; // 0.0 oder 1.0
        }
    }
}

// ------------------------------------------------------------
// main: EMG laden -> Fenster -> RMS -> LIF-Spikes
// ------------------------------------------------------------
int main(void) {

    double grid[GRID_Y][GRID_X];
    EMGData *emg = malloc(sizeof(EMGData));
    if (!emg) {
        fprintf(stderr, "Fehler: Konnte EMGData nicht allozieren.\n");
        return 1;
    }
    memset(emg, 0, sizeof(EMGData));

    if (!load_emg_csv(CSV_PATH, emg)) {
        free(emg);
        return 1;
    }

    if (emg->num_samples < WINDOW_SIZE) {
        fprintf(stderr, "Zu wenige Samples (%d) für ein Fenster von %d.\n",
                emg->num_samples, WINDOW_SIZE);
        free(emg);
        return 1;
    }

    double V[NUM_CHANNELS] = {0.0};
    int    spikes[NUM_CHANNELS] = {0};

    int num_windows = (emg->num_samples - WINDOW_SIZE) + 1;

    printf("Verarbeite %d Fenster...\n\n", num_windows);

    for (int w = 0; w < num_windows; w++) {
        int start_idx = w;

        EMGWindowFeatures feat;
        compute_window_rms(emg, start_idx, &feat);

        lif_encode_window(&feat, V, spikes);
        spikes32_to_grid8x8(spikes, grid);

        if (w < 3) {  // nur wenig Debug
            print_features(w, &feat);
            print_spikes(w, spikes);

            char label[64];
            snprintf(label, sizeof(label), "Fenster %d - Grid", w);
            print_grid(label, grid);

            uint64_t hv = grid_to_hv(grid);
            printf("Fenster %d - Hypervektor:\n", w);
            print_hv(hv);
        }
    }

    free(emg);
    return 0;
}

