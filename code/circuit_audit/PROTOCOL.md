# Verifying and explaining the frozen four-qubit segmentation head

Run the commands below from the project’s `code` directory with the dependencies in `requirements.txt`. Both scripts use the saved primary seed 20261211 checkpoints and create CSV and JSON files beneath the specified output directory.

```bash
python circuit_audit/verify_circuit.py --out ../audit-replay
python circuit_audit/explain_heads.py --data "/path/to/BraTS" --out ../audit-replay
```

The first command needs the checkpoint and code only. It compares the released pair-index simulator with an independent dense float64 implementation. The reference simulator constructs the RY gate layers as tensor products and each controlled NOT as a sum of control projectors. With 64 reproducible angle settings (zero input, alternating limits and 62 uniform draws), it compares all four Z expectations. For each combination of 12 rotation angles and four Z expectations it compares the deployed reverse derivative with half the difference between two independently calculated expectations at shifts of plus and minus pi/2. Parameters 0 through 3 in the CSV are input angles. Parameters 4 through 11 are trainable rotations in the two blocks. The tolerance is absolute error of 1e-5. These are software checks.

The second command uses the original eight test visits and verifies all 40 input file digests. It samples the same 256 MRI-supported patches per person for both primary matched heads (512 circuit/classical predictions per person before perturbation). Patch sampling is uniform on the stride-two support with seed 20261212 plus the numeric subject identifier. The supplied mask only labels the sampled tumor count. For each location, the model evaluates the whole-tumor probability for all sixteen subsets of the four MRI contrasts, replacing omitted channels with zero in standardized space at every patch position.

The exact grouped Shapley contribution averages the marginal contribution of each contrast over all orders. The sum of contributions equals the full probability minus its zero-reference value. The descriptive deletion measure compares the probability drop from removing the highest signed-contribution contrast with the mean of the four possible single-contrast removals. It tests the fitted model’s response to the specified intervention.

The LIME-style linear surrogate uses a constant and four contrast-inclusion indicators. Each of 16 fits leaves out one coalition, fits weighted least squares on the other 15, and predicts the held-out model probability. Coalition weights are exp[-((1 − retained-channel fraction)/0.5)²]. The error metric averages absolute held-mask errors using those same weights, averages over sampled patches and weights the eight independent subjects equally. This fit is local to the specific patch and fixed background-replacement rule. There is no image-reader reference for the surrogate.

For the fitted circuit we additionally differentiate whole-tumor probability with respect to the four encoded rotation angles at the fully observed patch. The comparison uses the exact parameter-shift identity for the Pauli-Z expectations, then the chain rule through the fitted classical four-class readout and softmax. This gives sensitivities in latent angle coordinates, distinct from the MRI-contrast attributions above. Both explainers run after fitting and add no training penalty. Neither measurement estimates a hardware advantage, human trust or clinical benefit.

The public outputs contain subject-level and group summaries, fitted-checkpoint digests and software-probe derivative records. The scripts do not export patches or patient image intensities.
