# Paper preparation and handoff checklist

## Template status

No instructor-provided Word template was found in the workspace. IEEE lists official Word downloads in US Letter and A4. Direct downloads of both variants failed with curl error 7 connecting to `www.ieee.org:443`, and the IEEE site blocked automated access through the browser fetch tool. No official template file could be copied. [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/) · [IEEE-hosted Word template listing](https://cai.ieee.org/2025/manuscript-templates-for-conference-proceedings/)

The working scaffold uses a single-column title and a two-column body in native DOCX. Its provisional A4 page size is a drafting convenience. It must be transferred to the instructor-approved official template for final layout. Confirm A4 versus Letter with the course requirements and preserve the official download untouched. Apply the template's own paragraph, caption, reference and column styles. A native Word rendering check could not complete in the local Office automation environment. Structural checks opened every DOCX ZIP/XML part and verified section layout and native object counts. Confirm visual layout and equation rendering in Word after transfer.

## Prepared

- [x] Working title and supplied author, institution, school, and course details.
- [x] Abstract and index-term placeholders, I–VI sections, A–E subsections, acknowledgement and references.
- [x] Student prompts and word targets for all sections, plus separate fact and source notes.
- [x] Six editable Word tables and eleven native Office Math objects.
- [x] Claim ledger with full precision, source path and row selector. Direct copied aggregates were compared to original CSV rows. Controlled loss aggregates were recalculated from the saved seed-level validation runs.
- [x] Nine alphabetically ordered verified citation candidates and claim mapping. Unverified Chen–Zhao–Kumar item excluded.
- [x] Placement notes for preferred graphics and optional replacements. Existing result artwork retained at its original resolution.
- [x] Original benchmark and budget sensitivity are labeled separately. No new training or test evaluation was run.

## Student author sign-off before submission

- [ ] Write original first drafts of Methods and Results from the evidence and cross-review each other's numerical selections.
- [ ] Write Introduction, Related Work, Discussion and Conclusion, then finish the abstract and index terms.
- [ ] Include only displays essential to the argument. Consider merging Tables I and II, selecting a few representative rows from III and IV, and using Fig. 3 or Table V. Keep Table VI and sensitivity figures supplementary.
- [ ] Verify each cited entry, disclosure scope, and exact wording about the local BayesianRidge and bounded forest methods.
- [ ] State validation versus held-out in captions, and give seed count, sample SD, and timing boundaries where applicable.
- [ ] Apply the official IEEE template, set two columns where specified, verify no more than three heading levels, inspect tables and equations in Word, and check the complete pagination against the **six-page cap including references**.
- [ ] Remove all drafting cues and template guidance after review and author approval. Verify author details, bibliographic numbering and AI acknowledgement. Generate the final PDF only after these steps.

Run `.venv/Scripts/python.exe -m src.paper_preparation` from the repository root to refresh the drafting components and claim ledger from the saved artifacts. The generator rewrites the scaffold and components. Keep author prose in a separate template copy before regenerating.

