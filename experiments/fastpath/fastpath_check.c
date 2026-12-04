/* Reads one text per line from stdin, prints "label confidence" per line. */
#include <stdio.h>
#include <string.h>

#include "fastpath.h"

int main(void) {
    static char line[1 << 16];
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\n")] = 0;
        int label;
        double conf;
        m_fast_scores(line, &label, &conf);
        printf("%d %.17g\n", label, conf);
    }
    return 0;
}
