# Changelog

## 1.1.0

### Added
- `POST /forget` deletes the chunks of some texts, and of every text that nobody used for some days.
- `/retrieve` gives the score of each piece (`scores`).

### Changed
- An error is one sentence that says what to do. The log has the details.
- One model that fails does not lose the results of the others (`failed`).
- Empty questions, an empty dataset and chunk sizes that cannot work are refused (422).

### Fixed
- The first questions about a new document came together and some of them failed. Now one of them loads the document and the others wait.

### Security
- The model gets every text from outside between marks that the text cannot close, with the rule not to follow it.
- A text or a list over the limit gets a 422, and so does a request for more than 50,000 answers.
- A `regex` check stops after one second for each answer.
- Current packages: `langchain-text-splitters` 1.x and the MLflow 3 client.
- A PDF is read in a process of its own with limits for the time, the memory, the pages and the text.


## 1.0.0 (2026-12-22)

### Changed
- Renamed to Evenbeam: the repository and the package are `evenbeam-rag` (was `rag-benchmark-lab`). The lab uses `evenbeam_sdk` (was `llmops_common`). The compose service name does not change.
- README: the current API and the Studio nodes, in plain technical English.

