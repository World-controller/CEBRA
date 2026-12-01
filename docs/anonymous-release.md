# Anonymous release boundary

Run `python tools/export_anonymous.py --output dist/CEBRA-anonymous.zip` and submit that archive. The exporter uses an explicit source/documentation/configuration/test/model inventory, not the entire checkout. It performs a generic email, home-path and credential-text check, including neural checkpoint metadata, and produces deterministic file timestamps without filesystem-owner information.

Included: current public CLI and neural model, threshold-only BAOS, training/vector preparation, two converted coverage checkpoints, three dataset configurations, documentation, tests, fictional smoke fixtures, and attributed upstream reference sources.

Excluded: `.git`, environments, bytecode, pytest caches, experiment outputs, implementation/review notes, private datasets, raw research checkpoints, old logistic-regression `.pkl` artifacts and the earlier `framework-1` images. The paper framework is shown in [the PNG preview](../assets/framework.png), with [the original vector PDF](../assets/framework.pdf) included.

The local repository's remote URL and commit history are **not rewritten**. They can contain identifying metadata, so a working checkout is not itself an anonymous distribution. Do not use a raw directory zip or include a `.git` folder. The public README/support instructions do not require a personally identifying repository URL.

Before submitting, additionally scan the exported archive against the submitting authors' private names/affiliations/handles list; that private list should not itself be placed in the code package. Preserve third-party license and citation attribution: those names identify dependencies, not the submitting authors. Anonymous packaging does not authorize deleting legally required copyright notices.
