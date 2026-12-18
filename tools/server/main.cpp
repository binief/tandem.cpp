#include <cstdio>
#include <cstring>

int llama_server(int argc, char ** argv);

int main(int argc, char ** argv) {
    // tandem.cpp: llama-server keeps llama.cpp's defaults; tandem-server (tandem-main.cpp) adds ours. Both take every flag.
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "--version") ||
                !strcmp(argv[i], "--usage") || !strcmp(argv[i], "--completion-bash")) {
            quiet = true;
        }
    }
    if (!quiet) {
        fprintf(stderr, "llama-server: llama.cpp's defaults. tandem-server takes the same flags and adds tandem.cpp's "
                        "(expert cache when the model does not fit in VRAM, MTP head when one is next to the model).\n");
    }
    return llama_server(argc, argv);
}
