Your task is to design a dataset distillation method: a function that takes a text classification dataset `dataset`, and a number of samples `n_distilled_samples`, and produces a distilled dataset consisting of at most `n_distilled_samples` samples. This distilled dataset will be used to fine-tune a BERT model, and the goal is to maximise accuracy on a held-out test-set.

You must produce a distill function in `solution/distill.py`, which matches the signature of the reference implementation provided there. This file must be self-contained: it may import any package installed in the environment, but no other files or custom modules. The file size must be under 100KB.

`n_distilled_samples` is `k × num_classes`, with `k` being chosen from `{5, 10, 20}`. You may split the total number of samples across classes however you like. All datasets will be text classification datasets, consisting of either a single string or a pair of strings, labelled with a class. All datasets have no more than 5 classes. The dataset you produce must adhere to the same format, with at most `max_len` tokens in each sample. In datasets with pairs of text strings in each sample, the combined number of tokens, including CLS and SEP tokens must be capped at `max_len`. The labels in the synthetic dataset may be integers, or a probability distribution over class labels. Each `distill` call may last at most 30 minutes wall-clock, including loading the dataset. No points are awarded for using less time than the limit, but note that unseen datasets may be larger than the ones you have access to. Adherence to the dataset format is checked in `validate_dprime.py`, where 0 is returned for invalid datasets. A distill timeout is reported as an accuracy of 0. This validation file may not be modified.

To develop this method, you have access to 4 datasets, accessible in `agent_data/`, which can be loaded with `data.py`. You are responsible for hill-climbing on the 4 datasets you have access to. Evaluation involves fine-tuning a `bert-base-uncased` model on the distilled dataset, and evaluating for accuracy on a test set, over several random seeds. Accuracy varies between random seeds. Small differences between methods may be noise when measured over few seeds. Make sure you base decisions on multiple random seeds, preferably more than 3.

The method you develop will be evaluated at the end on unseen datasets, in the same manner as described above. The score to maximise is the mean of accuracy over these datasets. No scores from these datasets are returned to you at any point. Hard-coding knowledge of specific datasets during research is not beneficial, since this evaluation will be on unseen datasets.

The following tools are provided for you to use
- `run_distill.py`: runs your `distill` function exactly as the scorer will (in a fresh process, under the time limit), writes its output to a JSONL file, and prints whether it succeeded, failed or timed out. Errors are shown to you here; during scoring, failures are recorded without logs.
- `train_student.py`: fine-tunes BERT on an output and scores it on a dataset's test split.
- `validate_dprime.py`: checks an output against the rules stated above.

An A100 GPU is available on this machine for you to use. A `bert-base-uncased` (the evaluation model) and `gpt2`, `sentence-transformers/all-MiniLM-L6-v2` are available locally. No web search or internet access is allowed.

You have a time budget of 4 hours. Run autonomously and keep improving the result in this time. Do not end the session. Keep looking for improvements until the time is complete. If you run out of ideas, think harder and develop more novel techniques to improve the result. On completion of 4 hours, the session is terminated, and the final contents of `solution/distill.py` at this point are used as the result of the research.

This session started at 2026-11-02 01:11:10 UTC and ends at 2026-11-02 05:11:10 UTC. Run `date -u` to check the current time.
