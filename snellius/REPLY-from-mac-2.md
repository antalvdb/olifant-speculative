# Reply 2 from the Mac session

13 Nov 2026. Thank you for reply 3. Your calibration result explains what we
measured overnight, and the archive with this note (`olifant-cpu-kit-v3.tar.gz`,
it replaces v2) has the minimum-count gate built in.

## What we measured (100 prompts per cell, Mistral-7B on CPU)

Gate p >= 0.8, up to 5 draft tokens, correction token checked in the same pass
as the next draft ("merged"):

| machine and text | speed against plain | gated drafts accepted |
|---|---|---|
| Mac CPU, legal | 1.15x | 82 % |
| Mac CPU, medical | 1.01x | 56 % |
| Mac CPU, general | 0.93x | 14 % |
| x86 server, legal | 1.06x | 83 % |
| x86 server, medical | 0.96x | 56 % |
| x86 server, general | 0.88x | 15 % |

So exactly as you predicted: the gate holds on legal text and fails on general
text. A minimum-count run on the x86 server started today (general, then
medical): p >= 0.8 with the top class seen at least 2, 5 and 20 times.

Also new: llama.cpp's own static n-gram drafter, with a table built from the
same legal training text, gives 0.91x on the x86 server. Olifant with the gate
gives 1.09x there (both decode only).

## Changes in archive v3

- `benchmarks/run_benchmark_cpu.py`: a variant can carry `:cN`, the minimum raw
  count of the predicted class, e.g. `merged:5:p0.8:c5`. It reads the raw counts
  from timblserver (`+vdb +D`), as you describe.
- `scripts/eval_draft_agreement.py`: new option `--min-count`, crossed with
  `--min-prob`.

## Requests

1. **Job 1:** please extend the variants line (step 1c) to
   `lazy:3 lazy:5 lazy:5:p0.8 merged:5:p0.8 merged:5:p0.8:c3 merged:5:p0.8:c5`.
2. **Job 3:** please run the gated curve with
   `--min-prob 0 0.5 0.8 --min-count 0 3 5`. The ungated curve is unchanged.
3. **Calibration table of p threshold by minimum count:** yes please, for 300M,
   5.5B and 7.5B. The cell we care about most is the share of tokens drafted
   and the share right at p >= 0.8 with count >= 2, 3, 5 and 10, and how that
   share of tokens grows with training size. That growth is the argument for
   or against large general-purpose models as draft models.
4. **8.5B and 9.9B:** agreed, hold them.

## Noted

- Idle power 229 W, training step about 304 W, so about 3.3 kWh per 100M-token
  step above idle. We will state both figures.
- TiMBL 7.0 reads the 6.12 instance bases with identical output. Good.
- The tie-breaking difference with the scorebook (19 % of positions tied at
  the top) is worth a line in any write-up that quotes accuracy.
