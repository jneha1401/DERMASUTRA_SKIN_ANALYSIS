# Sample photo sets

Each folder in `sets/` holds three photos of one person: `front.jpg`, `left-side.jpg`
and `right-side.jpg`. They are six of the fifteen people in the public preview of:

> UniData, *Facial Skin Condition Dataset* (preview).
> https://huggingface.co/datasets/UniDataPro/facial-skin-condition-dataset

**The files are unmodified.** Folder numbers are the dataset's own person ids,
zero-padded. Unmodified matters for the licence below: it is the only form in which
these may be passed on.

## Licence: CC BY-NC-ND 4.0

The dataset card states **CC BY-NC-ND 4.0**. The three letters are three separate
conditions, and they are not equally forgiving:

- **BY — attribution.** Credit UniData and link the dataset. This file and the README
  both do.
- **NC — non-commercial.** A prototype or a public code repository is the ordinary
  reading of non-commercial. Putting these faces in a sales demo, a pitch deck, a
  marketing page or anything sold is **not**, and that is a judgement for whoever is
  doing it — this file cannot settle it.
- **ND — no derivatives.** Verbatim copies may be redistributed; adaptations may not.
  That is why the files here are untouched: not cropped, not resized, not retouched.

  The measurements computed from them (`web/data/report-*.json`) **are** in this
  repository, and that is the one judgement call in this file. A report holds no
  image data — it is counts, coordinates in a face frame, and labels. The reading
  taken here is that measuring something is describing it, not adapting it, the way
  a list of a painting's dimensions is not a copy of the painting. That reading is
  arguable, and an earlier version of this file took the cautious one and kept the
  reports out. They are here now because the published page is static and has no
  pipeline behind it: without them the live site renders nothing at all.

  If you disagree with that reading, the reports are rebuilt from the photographs
  in one command, so removing them from a fork costs nothing.

## What that means for this repository

The photographs are redistributed here under those terms, with credit, because they
are the inputs a reader needs in order to run the demo and get the same results.
Nothing is cropped, resized or retouched.

## Before you reuse them

- Keep them unmodified, keep the credit with them, keep the use non-commercial.
- If any of those three does not hold for what you are doing, replace them with
  photographs from consenting people or buy a licence from UniData. Any folder
  dropped into `sets/` with the same three file names appears in the demo
  automatically.
- These are identifiable faces. The subjects consented to the dataset; that is not
  the same as consenting to every later use of it.

## What the preview cannot do

It carries no skin-condition labels, only id and gender, so it cannot be used to score
the detector. Nothing in this project claims an accuracy figure, and this is why.

No three-view face dataset with a permissive licence was found. The other candidates
were the same vendor's Kaggle listings (same licence) and clinical sets that are not
public.
