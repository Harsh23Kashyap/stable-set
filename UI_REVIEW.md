# Interface checks

The local application was exercised through the native in-app browser. This is a self-review using the UI skill’s hierarchy, edge-case, motion and slop guidance, not an independent design review or a spoken screen-reader certification.

## Completed

- All256 contexts loaded; three budget views per context rendered:768 native views. Every inspected view had all10 arm rows,10 plot points and a nonempty returned-set comparison. No console errors in that sweep.
- All12 seed/budget choices additionally checked in a representative context. Every3,072 source projection and12,288 native call records independently checked by `verify_release.py`.
- False-agreement shortcut, context search, zero-match recovery, selected case URL and reload tested.
- Notes: Cancel discards edits; Save retained notes; dialog Escape returns focus to its trigger. Actual downloaded JSON equals the complete saved context, case and native call subset, including the entered notes. Private proof is retained outside the published runtime.
- Error/work limits produce a recorded-arm recommendation; zero error limit produces no eligible arm in the tested case. The page explains that this is not a deployment certificate.
- Finite Play/Stop/Next, keyboard stepping and focus tested. No infinite autoplay; chart values do not animate on mount. Reduced-motion behavior is code-reviewed; OS reduced-motion emulation was not performed.
- Real missing index404 and case404 states hide unavailable results and offer Retry. Restoring each file and clicking Retry recovers. Initial case-withholding probe reused a cached body, so it is excluded as failure-state proof; fetch now revalidates cached data and the new-tab404/retry check passed.
- Light/dark loaded-page axe scan:0 violations,46 passes,18 contrast nodes requiring manual review in each theme. The initial connection-refused audit-server attempt and cross-frame click failures are not counted as successful audits.
- Native responsive widths320,390,800 show matching document widths without page overflow. Charts/tables can scroll within their own labeled regions. Phone labels were initially too small; the set diagram now has a readable minimum width inside a scroll region.
- Text-only enlargement at390 with root32px initially overflowed to532px. Fixed grid minimum sizes and wrapping actions; recheck390/390 with no non-chart/table overflow. This is not an actual browser-zoom test.

## Visual decisions and limits

A pale blue-gray drafting surface, graphite text and ochre actions keep the question/result prominent. The returned-key comparison carries the project’s identity; no stock illustration, glow, decorative gradient or repeating card grid. The first cream/terracotta treatment was replaced during critique. Body text is concrete, controls use task verbs, all headline numbers include denominators or a named reference. A short opening leads to the real case; methods/results/failure history are disclosures.

SVG/tooltips are accompanied by an exact arm table, overlap sentence, captions and full JSON export. Tiny per-key marks are not a complete keyboard inspection interface; exported IDs and ranks are the exact alternative. Screen-reader speech, full SVG contrast, forced-color mode, actual zoom and cross-browser checks remain unperformed. The ten-arm plot can have overlapping points; its table retains each exact value.

No hosted or performance pass is implied by these local checks. Publication evidence and first official performance response are recorded separately after deployment.
