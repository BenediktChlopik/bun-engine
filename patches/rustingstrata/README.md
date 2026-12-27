Our changes to [RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.1 by Vasyl Trefilov (RustingStrata License 1.0,
`LICENSE-RustingStrata`; the patches are under the same licence), applied to the commit that the submodule `third_party/rustingstrata` records.
`rusting build` compiles with them.

| patch | switch | from |
|---|---|---|
| 01 | `STRATA_DRAFTBRIDGE=1` (`rusting run --bridge`): MTP drafts merged with what followed the same words earlier; `STRATA_SPECFIT=1` (`--specfit`): checks only as many drafts as pay off | ours |
| 02 | `STRATA_SAVED_HOST=1` (`rusting run` sets it on a card of 8 GB or less): the saved copy of the recurrent state, about 66 MB, is in RAM, so 1.9.1 places as many experts as 1.9.0 | ours; the cause: [upstream issue 656](https://github.com/RustingStudio/RustingStrata/issues/656) |

Off unless asked, never run on a card. The version is held on purpose: see AGENTS.md, "Engines".

Uses RustingStrata by Vasyl Trefilov.
