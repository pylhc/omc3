from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING

from generic_parser import EntryPoint

from omc3.model.accelerators.accelerator import (
    AccElementTypes,
    Accelerator,
    AcceleratorDefinitionError,
)

if TYPE_CHECKING:
    from typing import ClassVar

    from generic_parser import EntryPointParameters


class Generic(Accelerator):
    """Use MAD-X compatible patterns for element names. Only Python regex syntax is checked."""

    NAME = "generic"
    RE_DICT: ClassVar[dict[str, str]] = {
        AccElementTypes.BPMS: r"^B.*",
        AccElementTypes.MAGNETS: r".*",
        AccElementTypes.ARC_BPMS: r"^B.*",
    }

    @staticmethod
    def get_parameters() -> EntryPointParameters:
        params = Accelerator.get_parameters()
        params.add_parameter(
            name="bpm_regex", type=str,
            help="Pattern for BPM names.",
        )
        params.add_parameter(
            name="arc_bpm_regex", type=str,
            help="Pattern for arc BPM names. Follows bpm_regex when supplied.",
        )
        params.add_parameter(
            name="magnet_regex", type=str,
            help="Pattern for magnet names.",
        )
        return params

    def __init__(self, *args, **kwargs) -> None:
        parser = EntryPoint(self.get_parameters(), strict=True)
        opt = parser.parse(*args, **kwargs)
        bpm_regex = opt.get("bpm_regex")
        arc_regex = opt.get("arc_bpm_regex")
        patterns = {
            AccElementTypes.BPMS: bpm_regex,
            AccElementTypes.ARC_BPMS: bpm_regex if arc_regex is None else arc_regex,
            AccElementTypes.MAGNETS: opt.get("magnet_regex"),
        }
        overrides = {name: pattern for name, pattern in patterns.items() if pattern is not None}
        for name, pattern in overrides.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise AcceleratorDefinitionError(f"Invalid {name}_regex: {exc}") from exc

        if overrides:
            # Leave the subclass's patterns and mask method intact for calls without overrides.
            self.RE_DICT = {**self.RE_DICT, **overrides}
            self.get_element_types_mask = partial(self._get_element_types_mask, self.RE_DICT)
        super().__init__(opt)
