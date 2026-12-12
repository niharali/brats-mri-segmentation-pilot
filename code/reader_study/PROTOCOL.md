# Prospective reader study of MRI segmentation review

**Status.** This is an unadministered instrument and analysis plan prepared after peer review. The three distributed CSV templates contain headers only. No clinician observations, ethics decision, consent records or estimates of clinical benefit are included. The present instrument has not been psychometrically validated. It measures confidence in individual segmentation outputs, not general trust in AI.

## Question and design

For a fixed segmentation prediction on a deidentified glioma MRI, does showing four signed modality attribution maps change the probability that an MRI reader reports high confidence in the segmentation? Enroll qualified MRI readers using a documented eligibility rule, such as neuroradiologists or radiologists with documented brain-tumor MRI experience. Record eligibility, experience and training separately from responses. Choose the number of readers and independent cases in advance, with a precision or power justification that accounts for both reader and case variability. No completed sample size is implied by this plan.

Use the same frozen model, images, colors, navigation, default windowing, predicted segmentation and time allowance in both conditions. In the control display, show the four MRI sequences and the model segmentation. In the explanation display, add the signed modality contribution maps derived from the same prediction. Freeze color limits and labels across all cases. Do not show a reference mask, other readers' answers, model rankings, or case provenance to readers. Participants will see whether the explanation overlay is available. Show both interfaces on practice cases excluded from analysis, then describe the task with identical instructions.

Randomize each reader to mask-only first or attribution first using the supplied allocator; the number starting with attribution is floor(number of readers / 2). Each reader reviews each case once per period. Order cases independently within each reader-period, assign a new opaque trial identifier to each presentation, keep period 1 ratings inaccessible in period 2, and use a prespecified washout (proposed: four weeks). Record actual intervals, withdrawals, omissions and deviations. Recognition or carryover can persist after washout. Fix the instrument, criteria, case panel, model, seed, primary estimand and analytic plan before opening ratings. Obtain the applicable institutional determination and document any required consent before enrollment. Each reader completes ratings independently. Keep identifying and consent documents separate from the coded research table.

## Instrument for each presentation

Review the MRI and the candidate segmentation in the assigned viewer. Enter an integer response to each item, or leave it blank if unable to assess. A blank is missing data. Do not include names, patient identifiers or personal free text.

| CSV field | Question | Allowed responses |
| --- | --- | --- |
| confidence | How confident are you that this segmentation can be used for this image review without a major correction? | 1 = very low; 2 = low; 3 = intermediate; 4 = high; 5 = very high |
| clarity | How clear is the information available in the viewer for assessing this segmentation? | 1 = very unclear; 2 = unclear; 3 = neither; 4 = clear; 5 = very clear |
| error_present | In your judgment, is there a material segmentation error? | 0 = no; 1 = yes; blank = unable to assess |

Before first use, the clinical investigators should specify in writing what constitutes a major correction or material error, including region-specific examples. This binary judgment supports agreement analysis. It does not measure correctness without an independently adjudicated reference. Increased confidence can occur even for an incorrect prediction. Clinical accuracy, patient outcomes and general clinician trust are separate questions.

## Data entry and execution

The allocator and analyzer require Python and NumPy. The commands below run from the repository's code directory. Use a private working directory outside the repository, store a copy of this protocol with the enrollment materials, and retain the locked seed and allocation. The program creates new outputs; use a fresh output path for each independent run.

1. Copy readers_template.csv and cases_template.csv into the private directory and insert only study pseudonyms. The allocator requires at least two unique reader IDs and two case IDs for a balanced crossover; this input check is not a sample-size justification.
2. Run the allocator before sessions. The following integer is an example seed; record the one actually used.

       python reader_study/reader_study.py allocate --readers /private/readers.csv --cases /private/cases.csv --seed 314159 --out /private/allocation

3. Use private_assignment.csv to prepare the two sessions in order for each reader. Provide each participant only their own assigned presentations and trial aliases. Separate the coordinator's assignment key from readers and personnel preparing the locked scoring dataset. Fill only actual ratings into a private copy of blank_ratings.csv. Preserve missing values. Do not distribute the private assignment or completed forms in the public repository.
4. After data lock, run:

       python reader_study/reader_study.py analyze --assignment /private/allocation/private_assignment.csv --ratings /private/completed.csv --seed 271828 --out /private/reader_summary.json

## Prespecified analysis

The primary contrast is attribution minus mask-only in the fraction of confidence scores of 4 or 5, averaged equally over crossed reader-case pairs. The threshold follows the two response categories labeled high or very high. The difference in percentage points is 100 times the reported fraction difference. Report both arms' complete response distributions to show what thresholding omits. No weighted CTEM score or post-hoc coefficients enter the calculation.

For a complete confidence panel, the primary two-sided randomization test permutes the *reader's whole condition sequence* under the sharp null of no condition effect, fixing the observed period outcomes and preserving the original numbers in each sequence. This targets the enrolled reader/case panel under its actual design and assumes no differential carryover. Enumerate assignments through 100,000 combinations; otherwise use 100,000 random assignments with the specified analysis seed and the plus-one Monte Carlo correction. Report sequence counts and the minimum attainable p-value for a small sample when interpreting the result. An exploratory 95% percentile interval uses 10,000 crossed bootstrap draws, resampling readers within their sequence strata and cases with replacement. Preserve each selected reader-case pair's two ratings. Very small reader or case strata compromise interval precision. The interval and randomization test use different inferential constructions. There is one primary endpoint; report clarity distributions as descriptive secondary results.

For each condition, report raw pairwise agreement and Fleiss' kappa for binary material-error ratings on a complete reader/case panel. Kappa is undefined if chance agreement is one; the output then gives null for kappa and retains raw agreement. Readers are not paired into a fictitious consensus reference. Report denominators and item-specific missingness by arm. The provided analysis suppresses primary inference for incomplete confidence panels, and suppresses agreement estimates for an incomplete error panel in the affected arm. Address nonresponse transparently; any missing-data strategy must be prespecified and justified. A lack of submitted ratings produces a no_observations status and counts only. Only actual enrollment and rating data can answer the clinical question.
