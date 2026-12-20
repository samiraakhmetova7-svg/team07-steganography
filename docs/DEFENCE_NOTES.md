# Defence notes - questions to be ready for

Both team members must be able to explain every part of the code. Read the source next to these
answers; if an answer does not match what you see in the code, trust the code and fix this file.

## Concepts

**What is LSB replacement?** Each 8-bit colour sample's least significant bit is overwritten with one
message bit. A sample changes by at most 1, so PSNR stays above 51 dB even at full capacity (1 bit
per sample, expected half of the samples change).

**Why is the message encrypted first?** LSB hiding gives no secrecy once someone knows the method:
anyone can read the LSBs. Encryption makes the extracted bits random without the password, and AES-GCM
adds an authentication tag, so a wrong password or a modified image is detected.

**Why Argon2id and not SHA-256 of the password?** Passwords are guessable; a fast hash lets an attacker
try billions per second. Argon2id (RFC 9106) is memory-hard. Defaults: t=3, 64 MiB, 4 lanes
(OWASP minimum is 19 MiB, t=2, p=1). About 0.13-0.15 s per derivation on the test machine.

**Why HKDF after Argon2id?** One master key, two independent sub-keys (encryption key and scatter key)
- domain separation without a second slow derivation.

**What is in the header and why is it authenticated?** 37 bytes: version, flags, Argon2id t / log2(memory) /
lanes, 16-byte salt, 12-byte nonce, ciphertext length. It is the GCM associated data, so changing any
header bit makes decryption fail (tested: 520/520 header bit flips rejected).

**Why bound the header fields when parsing?** The header comes from an untrusted image. Without bounds an
attacker could ask for gigabytes of Argon2 memory or a huge length (denial of service). t 1-10,
log2(memory) 3-18, lanes 1-16, ciphertext 16 B - 64 MiB.

**Why the same generic error for every failure?** If "no data", "wrong password" and "modified" differed,
the tool would be an oracle (it would reveal whether an image carries a message).

**What does scatter mode add and what does it not?** The ciphertext goes to key-selected positions, so
it is not a contiguous block that a prefix test can find. It is not secure against RS analysis, which
looks at the whole image statistics. It makes the message fragile to cropping.

**Is nonce reuse possible?** A 12-byte random nonce AND a random 16-byte salt per message, so the AES key
is already different for every message; nonce reuse under one key cannot occur in normal use.

## Steganalysis

**How does the chi-square attack work?** LSB replacement with random bits equalises the counts of the two
values in each pair (2k, 2k+1). The statistic sums (n_2k - n_2k+1)^2 / (2 * mean) over pairs; a small
statistic (large p) means "pairs are equalised" - suspicious. Westfeld and Pfitzmann, 1999.

**Why does chi-square fail in your results?** Five of the 13 source images are already pair-balanced when
clean (z near 0), so a clean cover looks "embedded"; no threshold keeps false positives under 5%
(LOSO TPR = 0). On small crops it has little power as well. We report this as a finding, and do
not use chi-square in the default decision.

**What is RS analysis?** Groups of 4 samples are classified as Regular, Singular or neutral by a
smoothness function, under a flipping mask M and its negation. For natural images R_M ~ R_-M; embedding
breaks the relation. Solving a quadratic gives the estimated embedded fraction p
(Fridrich, Goljan, Du 2001).

**Why `rs_effective`?** Near full embedding the estimate explodes to large negative values; a clean
cover is never below about -0.6, so p <= -1 is treated as "very strongly embedded".

**What are the detector's numbers?** Threshold 0.10; false-positive rate 6.2% under leave-one-source-out;
detection at rate 0.1 about 0.4-0.6, at 0.2 about 0.92, at >= 0.3 about 0.95-1.0. Weak at 0.05 (about 0.13)
and below. Most false positives come from the grass and gravel textures.

**Why leave-one-source-out?** A fixed calibration/test split of sources gave 92% FPR on the test sources
(the calibration sources were unrepresentative). LOSO gives an honest estimate on unseen photos.

**Can an attacker defeat the detector?** Yes: embed very little (rate <= 0.05), use adaptive embedding
(HUGO, WOW, S-UNIWARD style) or +/-1 matching, or choose textured covers. State that in the limitations.

## Implementation and testing

**How do you prevent path or command injection?** No shell calls; `argparse` with `allow_abbrev=False`; output
paths are never overwritten without `--force`; extracted text has control characters stripped before printing;
the HTML report escapes every value and has a Content-Security-Policy meta tag; CSV cells starting with
`= + - @` are neutralised.

**Why no `--password` option?** Command-line arguments are visible in `ps` and shell history. Use a file,
an environment variable or the hidden prompt.

**What are the 64 test cases?** F01-F20 functional, S01-S28 security (tampering, wrong password, hostile
headers, oversize images, CLI abuse), D01-D14 detection, P01-P02 performance. All pass; line coverage is 95%.

**What was the hardest bug?** Peak-memory numbers were wrong because Linux reports the parent's memory for a
forked child; a tiny measuring helper process fixed it. Also S19 was flaky (see report, section on problems).

**What was NOT done?** No GUI, no JPEG-domain embedding, no adaptive embedding, no ML detector, no
comparison against StegExpose/zsteg or OpenStego/steghide (documented only). See future work.

## Academic honesty

An AI assistant produced the first draft of the code, tests, report and these notes. The course allows AI "for
learning and debugging" and requires a declaration (Appendix C). Be able to say exactly what the AI did,
and make sure you ran the tests yourselves and understand each function.
