# App quit reasons

What do people complain about when they give a mental health app one or two stars, and has it changed over the years?

I used 200,972 public Google Play reviews of 73 apps, from March 2011 to July 2023. About 41,000 of them are low-star reviews with some text in them.

![What one and two star reviews complain about](results/reasons.png)

## Findings

**Money comes first.** In a random sample of 400 low-star reviews, 30.0% complained about cost (95% interval 25.7 to 34.7). Another 13.5% were about billing, such as a trial that charged early or a subscription that was hard to cancel. The top three reasons are cost (30.0%), bugs (17.5%) and billing (13.5%).

**It has changed.** Cost complaints went from about 12% of low-star reviews in 2015 to 30% in 2023. Complaints about bugs went the other way, from 42% to 15%. Reviews also got harsher: 14% gave one or two stars in 2018, and 28% did in 2022.

![Complaint types by year](results/by_year.png)

**The surprise: 11% are about an app nobody asked for.** Google's Digital Wellbeing comes with many Android phones, and 46% of its low-star reviews are from people who want it gone. It has more low-star reviews than any other app here, so any chart of "mental health app complaints" that leaves this out is partly a chart about phone software.

**Apps fail in different ways.** Talkspace and Cerebral connect people with clinicians, and complaints about those people are common there: 51% at Talkspace and 40% at Cerebral, where billing is even higher (45%). For Fabulous it's billing (48%), for Calm it's cost (56%).

![Complaint types by app](results/by_app.png)

Developers do reply to unhappy people: 41% of one-star reviews got an answer, against 20% of five-star ones.

## How far to trust the numbers

The percentages in the first chart come from labels. The other two charts come from a classifier that learned from 200 of those labels, and it makes mistakes. This is how it did on the other 200:

| Complaint | Precision | Recall | F1 | Reviews in test |
|---|---|---|---|---|
| Login | 0.85 | 0.85 | 0.85 | 20 |
| Cost | 0.89 | 0.76 | 0.82 | 54 |
| Forced install | 0.80 | 0.83 | 0.81 | 29 |
| Bugs | 0.71 | 0.77 | 0.74 | 39 |
| Billing | 0.72 | 0.75 | 0.73 | 24 |
| People | 0.75 | 0.69 | 0.72 | 13 |
| Unhelpful | 0.47 | 0.60 | 0.53 | 15 |
| Privacy | 0.33 | 0.75 | 0.46 | 8 |
| Usability | 0.25 | 0.41 | 0.31 | 17 |
| Support | 0.67 | 0.15 | 0.25 | 13 |

Precision is how often it's right when it says a review has a complaint. Recall is how many of the real ones it finds. F1 combines the two. The bottom four are weak, so they carry a star in the charts. Don't quote them.

**The labels were made by an AI.** Claude read each of the 400 reviews and assigned the types; no person has checked them. The classifier scores therefore show how well it copies those labels. To check them yourself, `python -m app_quit_reasons.label_cli` shows the reviews one by one and saves your own labels.

## Run it

```bash
uv sync
uv run python -m app_quit_reasons.pipeline   # download, SQL, classifier, topics, charts
uv run streamlit run app.py                  # the same results as a page
uv run pytest
```

The download is 79 MB. The first run is slow on a laptop without a graphics card, because it has to turn 41,000 reviews into numbers. That step is saved, so later runs are much faster.

## How it works

1. `download.py` fetches the dataset in pieces and checks it arrived intact. `load.py` puts it in DuckDB and counts what's wrong with it: 21 empty reviews and 4,405 exact repeats.
2. The five queries in `sql/` answer the simple questions first.
3. `labels/types.yaml` has ten complaint types, written after reading 200 random low-star reviews. A review can have several types or none.
4. `classify.py` turns each review into 384 numbers with a small language model, then trains one yes/no classifier per type.
5. `topics.py` runs BERTopic, which groups reviews without seeing the labels, as a check on the list of types.

BERTopic found 13 groups in a sample of 8,000 reviews. Its groups for login, crashes, forced installs and cost match the list well. It also split out things the list lumps together, such as meditation, sleep sounds and personality tests.

## What didn't work

- BERTopic put 2,777 of the 8,000 reviews in no group at all.
- Three out of four reviews the classifier calls "usability" are something else, and it finds only 2 of the 13 complaints about support. Some types had very few examples to learn from.
- Reviews before 2015 are too rare to chart. 2011 to 2014 has 75 low-star reviews in total.

## Limits

- Reviews are written by people annoyed enough to post. They can't tell you why everyone else quit, or how many did.
- These are Google Play reviews only, and the dataset's authors chose the apps.
- The yearly change is partly a change in which apps were popular. Digital Wellbeing arrived in 2018, for example.
- This project reads app reviews. Nothing in it diagnoses, screens or advises anyone. Reviews are described here and never quoted, because some tell personal stories.

## Credits

Data: MHARD, the Mental Health App Reviews Dataset ([doi.org/10.5281/zenodo.22863690](https://doi.org/10.5281/zenodo.22863690)), CC BY 4.0. Embeddings: all-MiniLM-L6-v2 from Sentence Transformers. Code: MIT licence.
