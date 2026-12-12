# Local HTTP benchmark

The endpoint accepts one of eight archived test visit identifiers on a loopback-only service. Place the authorized four NIfTI contrasts under the case paths described in STEPS.txt. Keep individual case data local.

    python local_service/benchmark.py --data /path/to/Brats2023 --out /fresh/output

We loaded the archived primary hybrid and simulated-circuit checkpoints separately. For each, the first visit served as an untimed warm-up. We then measured one fresh HTTP connection for each of the eight test visits in the archived split order. The service used one request worker and one BLAS thread. The recorded machine reported an Intel Xeon Platinum 8573C CPU. Background load can vary.

The timer starts immediately before constructing the client connection and ends after writing and decoding the delivered array archive and PNG. The server measures reading four local MRI files, preprocessing on the stride-two working grid, segmenting all MRI-supported voxels, evaluating all 16 four-contrast coalitions for the whole-tumor probability, computing exact grouped Shapley values and deletion summaries, fitting a weighted linear surrogate to the same coalitions, calculating Grad-CAM and rendering a central-slice preview. The response comprises the mask, supported indices, four attribution values for each method at each supported voxel, and the rendered preview. The client inflates and checks the response, including PNG decoding. Reference segmentations are unnecessary for this timing. Raw patient-specific output is held locally only for each run.

The surrogate is an explicitly defined LIME-style ridge fit. Coalition indicators and an unpenalized intercept predict the 16 probabilities. Weights equal exp(−4m), where m is the omitted fraction of four inputs. The ridge term for each of the four coefficients is 0.001. Grad-CAM targets whole-tumor probability and uses the final four spatial sites of the convolutional branch, with gradients propagated through the trained output and the simulated circuit when present. Each attribution method has its own grouping and scale.

The reported percentiles interpolate between the eight observed per-volume elapsed times. Checkpoint initialization, remote acquisition, clinical network transmission, PACS, DICOM conversion, and queueing under concurrent requests are beyond this local timing experiment. The study reports seconds per volume; none of the measured requests finished in 200 milliseconds.
