/* Tier 0 fast path: intent classification with generated C tables. */
#ifndef FASTPATH_H
#define FASTPATH_H

/* Returns 1 and writes the intent id to *label when the classifier is confident
 * (max probability >= FP_TAU), otherwise returns 0 and the caller asks the LLM. */
int m_fast(const char *text, int *label);

/* Same computation, always writes the best label and its probability. */
void m_fast_scores(const char *text, int *label, double *conf);

/* Name of an intent id, or 0 when out of range. */
const char *m_fast_label_name(int label);

#endif
