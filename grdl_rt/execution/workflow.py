"""
Workflow Models - Data models for image processing workflow definitions.

A workflow is a DAG (directed acyclic graph) of processing steps, each
referencing a GRDL image processor class with specific tunable parameter
values.  Linear pipelines are a degenerate case where each step depends
on its predecessor.  Workflows carry tags, execution phase annotations,
and can be serialized to Python DSL or YAML.

Author
------
Claude Code (Anthropic)

Contributor
-----------
Steven Siebert

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-02-06

Modified
--------
2026-02-11
"""

# Standard library
from collections import deque
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from grdl_rt.catalog.base import ArtifactCatalogBase
    from grdl_rt.execution.validation import ValidationError

# grdl-runtime internal
from grdl_rt.execution.resilience import RetryPolicy
from grdl_rt.execution.tags import ExecutionPhase, WorkflowTags

SCHEMA_VERSION = "3.0"

# Supported schema versions for backward compatibility
SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0", "3.0"}


class WorkflowState(Enum):
    """State of a workflow within a project."""

    DRAFT = "draft"
    TESTING = "testing"
    PUBLISHED = "published"


# Canonical ordering for phase validation (lower index = earlier phase)
PHASE_ORDER = {phase: i for i, phase in enumerate(ExecutionPhase)}


class ProcessingStep:
    """A single step in a processing workflow.

    Represents a GRDL image processor with a specific version and
    a set of tunable parameter values, plus optional resilience config,
    DAG wiring, conditional execution, and phase annotation.

    Parameters
    ----------
    processor_name : str
        Fully-qualified class name or short name of the processor.
    processor_version : str
        Semantic version of the processor (from @processor_version).
    params : Dict[str, Any]
        Tunable parameter values for this step.
    retry : RetryPolicy, optional
        Per-step retry configuration.
    timeout_seconds : float, optional
        Maximum wall-clock seconds for this step.
    id : str, optional
        Unique step identifier within the workflow.  Auto-assigned
        if not provided.
    depends_on : List[str], optional
        Step IDs this step depends on.  For linear workflows these
        are inferred automatically.
    condition : str, optional
        Expression evaluated at runtime to decide whether to execute
        this step (e.g., ``"metadata.band_count > 1"``).  If the
        expression evaluates to ``False``, the step is skipped and
        its input is propagated unchanged.
    phase : str, optional
        Execution phase annotation (one of :class:`ExecutionPhase`
        values).  Used for validation warnings.
    """

    def __init__(
        self,
        processor_name: str,
        processor_version: str = "",
        params: dict[str, Any] | None = None,
        *,
        retry: RetryPolicy | None = None,
        timeout_seconds: float | None = None,
        id: str | None = None,
        depends_on: list[str] | None = None,
        condition: str | None = None,
        phase: str | None = None,
        band_expansion: str | None = None,
        band_reduction: str | None = None,
        input_type: str | None = None,
        output_type: str | None = None,
        output_ports: dict[str, str] | None = None,
        position: tuple[float, float] | None = None,
    ) -> None:
        self.processor_name = processor_name
        self.processor_version = processor_version
        self.params = params or {}
        self.retry = retry
        self.timeout_seconds = timeout_seconds
        self.id = id
        self.depends_on: list[str] = list(depends_on) if depends_on else []
        self.condition = condition
        self.phase = phase
        self.band_expansion = band_expansion
        self.band_reduction = band_reduction
        self.input_type = input_type
        self.output_type = output_type
        self.output_ports = output_ports
        self.position = position

    def to_dict(self) -> dict:
        """Serialize to dictionary.

        Returns
        -------
        dict
        """
        d: dict = {
            "processor": self.processor_name,
            "version": self.processor_version,
        }
        if self.id is not None:
            d["id"] = self.id
        if self.params:
            d["params"] = self.params
        if self.depends_on:
            d["depends_on"] = list(self.depends_on)
        if self.condition is not None:
            d["condition"] = self.condition
        if self.phase is not None:
            d["phase"] = self.phase
        if self.retry is not None and self.retry.max_retries > 0:
            d["retry"] = self.retry.to_dict()
        if self.timeout_seconds is not None:
            d["timeout_seconds"] = self.timeout_seconds
        if self.band_expansion is not None:
            d["band_expansion"] = self.band_expansion
        if self.band_reduction is not None:
            d["band_reduction"] = self.band_reduction
        if self.input_type is not None:
            d["input_type"] = self.input_type
        if self.output_type is not None:
            d["output_type"] = self.output_type
        if self.output_ports is not None:
            d["output_ports"] = dict(self.output_ports)
        if self.position is not None:
            d["position"] = list(self.position)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingStep":
        """Deserialize from dictionary.

        Parameters
        ----------
        data : dict

        Returns
        -------
        ProcessingStep
        """
        retry = None
        if "retry" in data:
            retry = RetryPolicy.from_dict(data["retry"])
        position_raw = data.get("position")
        position = tuple(position_raw) if position_raw is not None else None
        return cls(
            processor_name=data["processor"],
            processor_version=data.get("version", ""),
            params=data.get("params", {}),
            retry=retry,
            timeout_seconds=data.get("timeout_seconds"),
            id=data.get("id"),
            depends_on=data.get("depends_on"),
            condition=data.get("condition"),
            phase=data.get("phase"),
            band_expansion=data.get("band_expansion"),
            band_reduction=data.get("band_reduction"),
            input_type=data.get("input_type"),
            output_type=data.get("output_type"),
            output_ports=data.get("output_ports"),
            position=position,
        )


class TapOutStepDef:
    """A tap-out step in a serializable workflow definition.

    Writes the current intermediate to disk without modifying it.
    Used in ``WorkflowDefinition`` for YAML/dict serialization.

    Parameters
    ----------
    path : str
        Output file path.
    format : str, optional
        Writer format override.  If ``None``, auto-detected from
        the file extension.
    id : str, optional
        Unique step identifier within the workflow.
    depends_on : List[str], optional
        Step IDs this tap-out depends on.
    """

    def __init__(
        self,
        path: str,
        format: str | None = None,
        *,
        id: str | None = None,
        depends_on: list[str] | None = None,
    ) -> None:
        self.path = path
        self.format = format
        self.id = id
        self.depends_on: list[str] = list(depends_on) if depends_on else []

    def to_dict(self) -> dict:
        """Serialize to dictionary.

        Returns
        -------
        dict
        """
        d: dict = {"tap_out": self.path}
        if self.id is not None:
            d["id"] = self.id
        if self.format:
            d["format"] = self.format
        if self.depends_on:
            d["depends_on"] = list(self.depends_on)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TapOutStepDef":
        """Deserialize from dictionary.

        Parameters
        ----------
        data : dict

        Returns
        -------
        TapOutStepDef
        """
        return cls(
            path=data["tap_out"],
            format=data.get("format"),
            id=data.get("id"),
            depends_on=data.get("depends_on"),
        )


class WorkflowDefinition:
    """A complete image processing workflow definition.

    Steps form a directed acyclic graph (DAG) via ``depends_on``
    references.  Linear pipelines are represented as a chain where
    each step depends on its predecessor (inferred automatically
    when no explicit ``depends_on`` is provided).

    Parameters
    ----------
    name : str
        Human-readable workflow name.
    version : str
        Semantic version of the workflow definition.
    description : str
        Description of what the workflow does.
    steps : List[Union[ProcessingStep, TapOutStepDef]]
        Processing and tap-out steps.
    tags : Optional[WorkflowTags]
        Workflow classification tags.
    state : WorkflowState
        Current state of the workflow.
    schema_version : str
        Schema version for serialization migration.
    """

    def __init__(
        self,
        name: str,
        version: str = "0.1.0",
        description: str = "",
        steps: list[ProcessingStep | TapOutStepDef] | None = None,
        tags: WorkflowTags | None = None,
        state: WorkflowState = WorkflowState.DRAFT,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.name = name
        self.version = version
        self.description = description
        self.steps = steps or []
        self.tags = tags or WorkflowTags()
        self.state = state
        self.schema_version = schema_version
        self._ensure_dag_consistency()

    def _ensure_dag_consistency(self) -> None:
        """Assign step IDs and infer linear deps if needed."""
        self._assign_step_ids()
        self._infer_linear_deps()

    def _assign_step_ids(self) -> None:
        """Auto-assign IDs to steps that don't have one."""
        for i, step in enumerate(self.steps):
            if step.id is None:
                step.id = f"step_{i}"

    def _infer_linear_deps(self) -> None:
        """If no step has explicit depends_on, chain them linearly.

        This preserves backward compatibility: old-style workflows
        with no depends_on are treated as linear pipelines where
        step N depends on step N-1.
        """
        has_any_deps = any(step.depends_on for step in self.steps)
        if has_any_deps:
            return
        for i in range(1, len(self.steps)):
            self.steps[i].depends_on = [self.steps[i - 1].id]  # type: ignore[list-item]

    def add_step(self, step: ProcessingStep | TapOutStepDef) -> None:
        """Append a processing or tap-out step to the workflow.

        Parameters
        ----------
        step : ProcessingStep or TapOutStepDef
        """
        self.steps.append(step)
        self._ensure_dag_consistency()

    def remove_step(self, index: int) -> ProcessingStep | TapOutStepDef:
        """Remove and return a step by index.

        Parameters
        ----------
        index : int

        Returns
        -------
        ProcessingStep or TapOutStepDef
            The removed step.
        """
        removed = self.steps.pop(index)
        self._ensure_dag_consistency()
        return removed

    def move_step(self, from_index: int, to_index: int) -> None:
        """Move a processing step from one position to another.

        Parameters
        ----------
        from_index : int
            Current position.
        to_index : int
            Target position.
        """
        step = self.steps.pop(from_index)
        self.steps.insert(to_index, step)

    def get_step(self, step_id: str) -> ProcessingStep | TapOutStepDef:
        """Look up a step by its ID.

        Parameters
        ----------
        step_id : str

        Returns
        -------
        ProcessingStep or TapOutStepDef

        Raises
        ------
        KeyError
            If no step with the given ID exists.
        """
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(f"No step with id '{step_id}'")

    def terminal_step_ids(self) -> list[str]:
        """Return IDs of steps that have no dependents (DAG sinks).

        Returns
        -------
        List[str]
        """
        all_ids = {s.id for s in self.steps}
        depended_on: set[str] = set()
        for step in self.steps:
            for dep in step.depends_on:
                depended_on.add(dep)
        return [sid for sid in all_ids if sid not in depended_on]  # type: ignore[misc]

    def topological_sort(self) -> list[list[str]]:
        """Topological sort returning parallelizable levels.

        Each level is a list of step IDs whose dependencies are all
        satisfied by previous levels.  Steps within a level can
        execute in parallel.

        Returns
        -------
        List[List[str]]
            Levels from root to terminal.

        Raises
        ------
        ValueError
            If the graph contains a cycle.
        """
        # Build adjacency and in-degree maps
        step_ids = [s.id for s in self.steps]  # type: ignore[misc]
        in_degree: dict[str, int] = {sid: 0 for sid in step_ids}  # type: ignore[misc]
        dependents: dict[str, list[str]] = {sid: [] for sid in step_ids}  # type: ignore[misc]

        for step in self.steps:
            for dep in step.depends_on:
                if dep in dependents:
                    dependents[dep].append(step.id)  # type: ignore[arg-type]
                    in_degree[step.id] += 1  # type: ignore[index]

        # Kahn's algorithm with level tracking
        queue: deque = deque()
        for sid in step_ids:
            if in_degree[sid] == 0:  # type: ignore[index]
                queue.append(sid)

        levels: list[list[str]] = []
        visited = 0

        while queue:
            level = list(queue)
            queue.clear()
            levels.append(level)
            visited += len(level)

            for sid in level:
                for dep_id in dependents[sid]:
                    in_degree[dep_id] -= 1
                    if in_degree[dep_id] == 0:
                        queue.append(dep_id)

        if visited != len(step_ids):
            raise ValueError("Workflow DAG contains a cycle — cannot determine execution order")

        return levels

    def validate_dag(self) -> list[str]:
        """Validate DAG structure.

        Checks:
        1. No duplicate step IDs.
        2. All depends_on references resolve to existing step IDs.
        3. Graph is acyclic.

        Returns
        -------
        List[str]
            List of error messages.  Empty if valid.
        """
        errors: list[str] = []

        # Check duplicate IDs
        seen_ids: dict[str, int] = {}
        for i, step in enumerate(self.steps):
            if step.id in seen_ids:  # type: ignore[operator]
                errors.append(
                    f"Duplicate step id '{step.id}' at indices " f"{seen_ids[step.id]} and {i}"
                )
            else:
                seen_ids[step.id] = i  # type: ignore[index]

        # Check all depends_on references resolve
        all_ids = {s.id for s in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                if dep not in all_ids:
                    errors.append(f"Step '{step.id}' depends on '{dep}' which " f"does not exist")

        # Check acyclic
        if not errors:
            try:
                self.topological_sort()
            except ValueError as e:
                errors.append(str(e))

        return errors

    def validate(
        self,
        catalog: Optional["ArtifactCatalogBase"] = None,
    ) -> list["ValidationError"]:
        """Validate this workflow definition before execution.

        Checks that all processors can be resolved, required parameters
        are present, parameter values satisfy type and constraint
        checks, and the DAG structure is valid.

        Parameters
        ----------
        catalog : ArtifactCatalogBase, optional
            Catalog for processor resolution.  If ``None``, uses the
            default discovery catalog.

        Returns
        -------
        List[ValidationError]
            Empty list if valid; otherwise, list of problems found.
        """
        from grdl_rt.execution.validation import validate_workflow

        return validate_workflow(self, catalog=catalog)

    def to_dict(self) -> dict:
        """Serialize to dictionary for YAML/JSON storage.

        Returns
        -------
        dict
        """
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "state": self.state.value,
            "tags": self.tags.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowDefinition":
        """Deserialize from dictionary.

        Handles both v1 (no schema_version) and v2 formats.

        Parameters
        ----------
        data : dict

        Returns
        -------
        WorkflowDefinition
        """
        schema_version = data.get("schema_version", "1.0")
        tags = WorkflowTags.from_dict(data.get("tags", {}))
        raw_steps = data.get("steps", [])
        steps: list[ProcessingStep | TapOutStepDef] = []
        for s in raw_steps:
            if "tap_out" in s:
                steps.append(TapOutStepDef.from_dict(s))
            else:
                steps.append(ProcessingStep.from_dict(s))
        return cls(
            name=data["name"],
            version=data.get("version", "0.1.0"),
            description=data.get("description", ""),
            steps=steps,
            tags=tags,
            state=WorkflowState(data.get("state", "draft")),
            schema_version=schema_version,
        )

    def to_catalog_artifact(
        self,
        *,
        author: str = "",
        license: str = "MIT",
    ) -> "Artifact":
        """Export this workflow definition as a canonical ``grdl.catalog.Artifact``.

        Satisfies the ``grdl.catalog.Catalogable`` protocol so workflows can
        be registered, curated, and served alongside ``grdl`` processors
        without ``grdl`` depending on ``grdl-runtime``.
        """
        import yaml

        from grdl.catalog.models import Artifact

        raw_tags = self.tags.to_dict() if self.tags else {}
        tag_dict: dict[str, list[str]] = {}
        for key, value in raw_tags.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                str_vals = [str(v) for v in value if v is not None and str(v) != ""]
                if str_vals:
                    tag_dict[key] = str_vals
            else:
                sval = str(value)
                if sval != "":
                    tag_dict[key] = [sval]

        yaml_str = yaml.safe_dump(
            self.to_dict(),
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )

        return Artifact(
            name=self.name,
            version=self.version,
            artifact_type="grdk_workflow",
            description=self.description,
            author=author,
            license=license,
            yaml_definition=yaml_str,
            tags=tag_dict,
            payload={
                "schema_version": self.schema_version,
                "state": self.state.value,
            },
        )
