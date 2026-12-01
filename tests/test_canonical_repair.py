import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from evaluation.detection.canonical import plan
from evaluation.detection.canonical import reassign_alias_members
from evaluation.detection.canonical import repair
from evaluation import read
from evaluation import save
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation.detection.observations import physical_export_export as export


class CanonicalRepairTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, lower_alias=False, multi=False):
        alias_id = 6 if lower_alias else 36
        entities = [
            dict(
                id=12,
                counted=True,
                observations=[100],
                secondary_observations=[] if multi else ["S:8:0"],
            )
        ]
        if multi:
            entities.append(
                dict(
                    id=24,
                    counted=True,
                    observations=[],
                    secondary_observations=["S:8:0"],
                )
            )
        entities.append(
            dict(
                id=alias_id,
                counted=True,
                observations=[200],
                secondary_observations=["S:8:1"],
            )
        )
        if multi:
            entities.append(
                dict(id=6, counted=True, observations=[201], secondary_observations=[])
            )
        for entity in entities:
            eid = entity["id"]
            entity.update(
                source_entity_ids=[eid + 1000],
                ownership_source_entities=[eid + 2000],
                crossshot_source_entities=[eid + 3000],
                association_source_scope=[dict(entity=eid + 1000, counted=True)],
            )
        primary = {str(i): e["id"] for e in entities for i in e["observations"]}
        secondary = {
            str(i): e["id"] for e in entities for i in e["secondary_observations"]
        }
        owners = {**primary, **secondary}
        canonical = ["100", "S:8:0"]
        aliases = {"100": "100", "S:8:0": "S:8:0", "200": "100", "S:8:1": "S:8:0"}
        if multi:
            aliases["201"] = "100"
        queries = [q for (q, anchor) in aliases.items() if q != anchor]
        proof = self.root / "proof.json"
        save(
            proof,
            dict(
                accepted=[
                    dict(
                        query=q, anchor=aliases[q], frame=8 if q.startswith("S:") else 5
                    )
                    for q in queries
                ]
            ),
        )
        receipt = dict(
            path=str(proof),
            sha256=sha(proof),
            accepted=len(queries),
            query_observations=queries,
            canonical_map=copy.deepcopy(aliases),
        )
        result = dict(
            version="frozen-input-version",
            formal_replaced=True,
            video_sha256="video",
            batch_receipt=dict(source_frame_count=20),
            entities=entities,
            N_all=len(entities),
            N_main=len(entities),
            count=len(entities),
            body_observation_to_entity=primary,
            secondary_observation_to_entity=secondary,
            face_node_to_entities={"face-a": [12], "face-b": [owners["S:8:0"]]},
            face_owner_overrides={"face-a": dict(entity=12, reason="existing-proof")},
            face_body_attachments={
                "face-a": dict(entity=12, observation_id="100", frame=5)
            },
            entity_map={f"source-{e['id']}": e["id"] for e in entities},
            maintenance_lineage={str(e["id"] + 100): e["id"] for e in entities},
            scope=[dict(entity=e["id"], counted=True, status="old") for e in entities],
            observation_aliases={
                q: dict(
                    query=q,
                    anchor=aliases[q],
                    frame=8 if q.startswith("S:") else 5,
                    independent_proof=copy.deepcopy(receipt),
                )
                for q in queries
            },
        )
        rows = []
        for oid, owner in owners.items():
            frame = 8 if oid.startswith("S:") else 5
            rows.append(
                dict(
                    id=oid,
                    source_id=oid,
                    frame=frame,
                    source_pid=owner,
                    role="primary" if oid in primary else "unconfirmed_secondary",
                    box=[1, 2, 8, 12],
                    raw_box=[0, 1, 9, 13],
                    pose=[[4, 5, 0.8]],
                    raw_pose=[[4, 5, 0.9]],
                    visible_region=None,
                    effective_feature=dict(state="unavailable"),
                    current_assignment=dict(entity=owner, status="assigned"),
                    assignment_state="assigned",
                )
            )
        faces = {
            fid: dict(
                entity=owners[oid],
                body_observation_id=oid,
                attachment_status="attached",
                frame=8 if oid.startswith("S:") else 5,
                face_box=[2, 3, 4, 5],
            )
            for (fid, oid) in [("face-a", "100"), ("face-b", "S:8:0")]
        }
        ledger = dict(
            schema="current_person_observations_v2",
            video="input.mp4",
            video_sha256="video",
            observations=rows,
            faces=faces,
            raw_candidates=[
                dict(id=f"D:{o['id']}", source=copy.deepcopy(o)) for o in rows
            ],
            current_assignment={
                k: copy.deepcopy(result[k])
                for k in ("entities", "N_all", "N_main", "count", "scope")
            },
            canonical_observation_ids=canonical,
            canonical_observation_map=aliases,
            canonical_alias_receipt=receipt,
            feature_receipt=dict(states=dict(unavailable=len(rows))),
        )
        return (result, ledger)

    def callbacks(self, ledger, count_all=True):
        calls = []

        def rescope(result):
            calls.append("rescope")
            for entity in result["entities"]:
                entity["counted"] = count_all
            result["scope"] = [
                dict(entity=e["id"], counted=e["counted"], status="fresh_scope")
                for e in result["entities"]
            ]
            result["N_all"] = len(result["entities"])
            result["N_main"] = result["count"] = sum(
                (e["counted"] for e in result["entities"])
            )
            result["version"] = "scope-intermediate-version"
            result["formal_replaced"] = True
            return result

        def materialize(result):
            self.assertEqual(calls, ["rescope"])
            calls.append("materialize")
            self.assertTrue(
                all((s["status"] == "fresh_scope" for s in result["scope"]))
            )
            self.assertEqual(result["version"], "frozen-input-version")
            self.assertFalse(result["formal_replaced"])
            fresh = copy.deepcopy(ledger)
            for key in (
                "canonical_observation_ids",
                "canonical_observation_map",
                "canonical_alias_receipt",
            ):
                fresh.pop(key)
            owners = {
                **result["body_observation_to_entity"],
                **result["secondary_observation_to_entity"],
            }
            for observation in fresh["observations"]:
                observation["current_assignment"]["entity"] = owners[observation["id"]]
            for fid, face in fresh["faces"].items():
                face["entity"] = result["face_node_to_entities"][fid][0]
            fresh["current_assignment"] = {
                k: copy.deepcopy(result[k])
                for k in ("entities", "N_all", "N_main", "count", "scope")
            }
            return fresh

        return (rescope, materialize, calls)

    def assert_ownership(self, result, ledger):
        owners = {
            **result["body_observation_to_entity"],
            **result["secondary_observation_to_entity"],
        }
        self.assertEqual(
            owners,
            {
                o["id"]: o["current_assignment"]["entity"]
                for o in ledger["observations"]
            },
        )
        self.assertEqual(ledger["current_assignment"]["entities"], result["entities"])
        for fid, face in ledger["faces"].items():
            self.assertEqual(face["entity"], result["face_node_to_entities"][fid][0])
            self.assertEqual(face["entity"], owners[face["body_observation_id"]])

    def test_noop_is_unchanged_and_does_not_call_callbacks(self):
        (base, ledger) = self.fixture()
        ledger["canonical_observation_ids"] = list(ledger["canonical_observation_map"])
        ledger["canonical_observation_map"] = {
            oid: oid for oid in ledger["canonical_observation_ids"]
        }
        base.pop("observation_aliases")
        before = copy.deepcopy((base, ledger))
        (rescope, materialize) = (Mock(), Mock())
        output = self.root / "noop"
        (result, fresh) = repair(base, ledger, rescope, materialize, output)
        self.assertIs(result, base)
        self.assertIs(fresh, ledger)
        self.assertEqual((base, ledger), before)
        rescope.assert_not_called()
        materialize.assert_not_called()
        self.assertFalse(read(output / "REPAIR.json")["changed"])
        for name, value in [
            ("input_result.json", base),
            ("result.json", base),
            ("input_ledger.json", ledger),
            ("ledger.json", ledger),
        ]:
            self.assertEqual(read(output / name), value)
        self.assertNotIn("canonical_export_repair", result)

    def test_uncounted_alias_and_uncounted_empty_entity_are_not_candidates(self):
        (base, ledger) = self.fixture()
        base["entities"][-1]["counted"] = False
        base["observation_aliases"] = {}
        self.assertEqual(plan(base, ledger), [])
        base["entities"][-1]["observations"] = []
        base["entities"][-1]["secondary_observations"] = []
        self.assertEqual(plan(base, ledger), [])

    def test_plan_uses_only_existing_hashed_proofs(self):
        (base, ledger) = self.fixture()
        before = copy.deepcopy((base, ledger))
        candidates = plan(base, ledger)
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(
            (candidate["a"], candidate["b"], candidate["accepted"]), (36, 12, True)
        )
        self.assertEqual(
            candidate["evidence"],
            [
                dict(
                    query=q,
                    anchor=ledger["canonical_observation_map"][q],
                    target=12,
                    frame=8 if q.startswith("S:") else 5,
                    proof={
                        k: ledger["canonical_alias_receipt"][k]
                        for k in ("path", "sha256")
                    },
                )
                for q in ["200", "S:8:1"]
            ],
        )
        self.assertEqual((base, ledger), before)

    def test_single_owner_fold_rescopes_rematerializes_and_preserves_inputs(self):
        (base, ledger) = self.fixture()
        before = copy.deepcopy((base, ledger))
        (rescope, materialize, calls) = self.callbacks(ledger)
        output = self.root / "single"
        (result, fresh) = repair(base, ledger, rescope, materialize, output)
        self.assertEqual(calls, ["rescope", "materialize"])
        self.assertEqual([e["id"] for e in result["entities"]], [12])
        self.assertEqual(result["entities"][0]["observations"], [100, 200])
        self.assertEqual(
            set(result["entities"][0]["secondary_observations"]), {"S:8:0", "S:8:1"}
        )
        self.assertEqual(result["N_all"], base["N_all"] - 1)
        self.assertEqual(result["count"], 1)
        self.assertEqual(plan(result, fresh), [])
        self.assert_ownership(result, fresh)
        self.assertEqual(fresh["faces"], ledger["faces"])
        self.assertEqual(fresh["raw_candidates"], ledger["raw_candidates"])
        for key in (
            "canonical_observation_ids",
            "canonical_observation_map",
            "canonical_alias_receipt",
        ):
            self.assertEqual(fresh[key], ledger[key])
            self.assertIsNot(fresh[key], ledger[key])
        self.assertEqual((base, ledger), before)
        metadata = result["canonical_export_repair"]
        self.assertEqual(metadata["base_sha256"], sha(output / "input_result.json"))
        self.assertEqual(metadata["ledger_sha256"], sha(output / "input_ledger.json"))
        self.assertEqual(metadata["base_path"], str(output / "input_result.json"))
        self.assertEqual(metadata["ledger_path"], str(output / "input_ledger.json"))
        self.assertEqual(metadata["folds"], plan(base, ledger))
        for flag in ("no_new_alias_decisions", "raw_observations_preserved"):
            self.assertTrue(metadata[flag])
        for flag in ("labels_used", "target_used", "reference_used"):
            self.assertFalse(metadata[flag])
        self.assertEqual(read(output / "input_result.json"), base)
        self.assertEqual(read(output / "input_ledger.json"), ledger)
        self.assertEqual(read(output / "result.json"), result)
        self.assertEqual(read(output / "ledger.json"), fresh)
        self.assertEqual(
            read(output / "REPAIR.json"),
            dict(
                changed=True,
                before=2,
                after=1,
                folds=metadata["folds"],
                all_raw_observations_retained=True,
            ),
        )
        physical = export(result, fresh)
        self.assertEqual(physical["person_count"], 1)
        self.assertEqual(
            physical["persons"][0]["observation_ids"], {"5": "100", "8": "S:8:0"}
        )

    def test_lower_alias_id_uses_existing_union_representative(self):
        (base, ledger) = self.fixture(lower_alias=True)
        before = copy.deepcopy((base, ledger))
        (rescope, materialize, _) = self.callbacks(ledger)
        (result, fresh) = repair(
            base, ledger, rescope, materialize, self.root / "lower"
        )
        self.assertEqual([e["id"] for e in result["entities"]], [6])
        self.assertEqual(result["body_observation_to_entity"], {"100": 6, "200": 6})
        self.assertEqual(set(result["secondary_observation_to_entity"].values()), {6})
        self.assertEqual(result["maintenance_lineage"], {"6": 6, "12": 6})
        self.assertEqual(
            result["entities"][0]["maintenance_source_entity_ids"], [6, 12]
        )
        self.assertEqual(result["entities"][0]["source_entity_ids"], [1006, 1012])
        self.assertEqual(
            result["entities"][0]["maintenance_source_provenance"]["12"][
                "source_entity_ids"
            ],
            [1012],
        )
        self.assertEqual(result["face_owner_overrides"]["face-a"]["entity"], 6)
        self.assertEqual(result["face_body_attachments"]["face-a"]["entity"], 6)
        self.assertEqual(set((f["entity"] for f in fresh["faces"].values())), {6})
        self.assert_ownership(result, fresh)
        self.assertEqual(export(result, fresh)["persons"][0]["person_id"], 6)
        self.assertEqual((base, ledger), before)

    def test_multi_owner_reassigns_every_candidate_without_unioning_canonical_owners(
        self,
    ):
        (base, ledger) = self.fixture(multi=True)
        before = copy.deepcopy((base, ledger))
        candidates = plan(base, ledger)
        self.assertEqual([(c["a"], c["b"]) for c in candidates], [(36, None), (6, 12)])
        reassigned = reassign_alias_members(base, candidates, ledger)
        self.assertEqual(reassigned["N_all"], 2)
        (rescope, materialize, calls) = self.callbacks(ledger)
        output = self.root / "multi"
        (result, fresh) = repair(base, ledger, rescope, materialize, output)
        self.assertEqual(calls, ["rescope", "materialize"])
        self.assertEqual([e["id"] for e in result["entities"]], [12, 24])
        self.assertEqual(
            result["body_observation_to_entity"], {"100": 12, "200": 12, "201": 12}
        )
        self.assertEqual(
            result["secondary_observation_to_entity"], {"S:8:0": 24, "S:8:1": 24}
        )
        self.assertEqual(
            result["canonical_repair_split_lineage"], {"36": [12, 24], "6": [12]}
        )
        self.assertEqual(
            result["canonical_repair_prior_maps"],
            {k: base[k] for k in ("entity_map", "maintenance_lineage")},
        )
        for field in ("entity_map", "maintenance_lineage"):
            self.assertEqual(
                result[field],
                {k: v for (k, v) in base[field].items() if v not in {36, 6}},
            )
        by_id = {e["id"]: e for e in result["entities"]}
        self.assertEqual(
            by_id[12]["canonical_alias_reassigned_from"],
            [
                dict(source_entity=36, observation="200"),
                dict(source_entity=6, observation="201"),
            ],
        )
        self.assertEqual(
            by_id[24]["canonical_alias_reassigned_from"],
            [dict(source_entity=36, observation="S:8:1")],
        )
        for entity in base["entities"][:2]:
            for key in (
                "source_entity_ids",
                "ownership_source_entities",
                "crossshot_source_entities",
                "association_source_scope",
            ):
                self.assertEqual(by_id[entity["id"]][key], entity[key])
        self.assertEqual(
            read(output / "input_result.json")["entities"], base["entities"]
        )
        self.assertEqual(result["face_node_to_entities"], base["face_node_to_entities"])
        self.assertEqual(fresh["faces"], ledger["faces"])
        self.assert_ownership(result, fresh)
        self.assertEqual(export(result, fresh)["person_count"], 2)
        self.assertEqual((base, ledger), before)

    def test_proof_tamper_fails_before_callbacks(self):
        (base, ledger) = self.fixture()
        save(self.root / "proof.json", dict(tampered=True))
        (rescope, materialize) = (Mock(), Mock())
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            repair(base, ledger, rescope, materialize, self.root / "tampered")
        rescope.assert_not_called()
        materialize.assert_not_called()
        self.assertFalse((self.root / "tampered" / "result.json").exists())

    def test_missing_and_inconsistent_proofs_are_explicit_errors(self):
        cases = (
            "no_alias",
            "no_proof",
            "no_path",
            "no_hash",
            "missing_file",
            "wrong_query",
            "wrong_anchor",
            "wrong_frame",
            "wrong_map",
            "no_query",
            "no_map",
            "no_queries",
        )
        for case in cases:
            with self.subTest(case=case):
                (base, ledger) = self.fixture()
                alias = base["observation_aliases"]["200"]
                ref = alias["independent_proof"]
                if case == "no_alias":
                    base["observation_aliases"].pop("200")
                elif case == "no_proof":
                    alias.pop("independent_proof")
                elif case == "no_path":
                    ref.pop("path")
                elif case == "no_hash":
                    ref.pop("sha256")
                elif case == "missing_file":
                    ref["path"] = str(self.root / "absent.json")
                elif case == "wrong_query":
                    alias["query"] = "201"
                elif case == "wrong_anchor":
                    alias["anchor"] = "S:8:0"
                elif case == "wrong_frame":
                    alias["frame"] = 8
                elif case == "wrong_map":
                    ref["canonical_map"]["200"] = "S:8:0"
                elif case == "no_query":
                    ref["query_observations"].remove("200")
                elif case == "no_map":
                    ref.pop("canonical_map")
                elif case == "no_queries":
                    ref.pop("query_observations")
                with self.assertRaises(ValueError):
                    plan(base, ledger)

    def test_missing_self_and_crossframe_canonical_anchors_are_explicit_errors(self):
        cases = (
            "no_mapping",
            "absent_anchor",
            "self_anchor",
            "missing_anchor_row",
            "missing_query_row",
            "not_canonical",
            "crossframe",
            "missing_frame",
            "no_owner",
            "self_owner",
            "absent_owner",
            "inconsistent_anchor_map",
        )
        for case in cases:
            with self.subTest(case=case):
                (base, ledger) = self.fixture()
                if case == "no_mapping":
                    ledger["canonical_observation_map"].pop("200")
                elif case == "absent_anchor":
                    ledger["canonical_observation_map"]["200"] = "absent"
                elif case == "self_anchor":
                    ledger["canonical_observation_map"]["200"] = "200"
                elif case in ("missing_anchor_row", "missing_query_row"):
                    missing = "100" if case == "missing_anchor_row" else "200"
                    ledger["observations"] = [
                        o for o in ledger["observations"] if o["id"] != missing
                    ]
                elif case == "not_canonical":
                    ledger["canonical_observation_ids"].remove("100")
                elif case in ("crossframe", "missing_frame"):
                    row = next((o for o in ledger["observations"] if o["id"] == "200"))
                    if case == "crossframe":
                        row["frame"] = 6
                    else:
                        row.pop("frame")
                elif case == "no_owner":
                    base["body_observation_to_entity"].pop("100")
                elif case == "self_owner":
                    base["body_observation_to_entity"]["100"] = 36
                elif case == "absent_owner":
                    base["body_observation_to_entity"]["100"] = 48
                elif case == "inconsistent_anchor_map":
                    ledger["canonical_observation_map"]["100"] = "S:8:0"
                with self.assertRaises(ValueError):
                    plan(base, ledger)

    def test_independent_faces_in_result_or_ledger_are_rejected(self):
        for field in (
            "face_node_to_entities",
            "face_owner_overrides",
            "face_body_attachments",
            "faces",
        ):
            with self.subTest(field=field):
                (base, ledger) = self.fixture()
                if field == "faces":
                    ledger[field]["independent"] = dict(
                        entity=36, attachment_status="detached"
                    )
                elif field == "face_node_to_entities":
                    base[field]["independent"] = [36]
                else:
                    base[field]["independent"] = dict(entity=36)
                with self.assertRaisesRegex(ValueError, "face"):
                    plan(base, ledger)

    def test_true_empty_counted_entity_needs_separate_repair(self):
        (base, ledger) = self.fixture()
        base["entities"][-1]["observations"] = []
        base["entities"][-1]["secondary_observations"] = []
        (rescope, materialize) = (Mock(), Mock())
        with self.assertRaisesRegex(
            ValueError, "no observations; needs separate repair"
        ):
            repair(base, ledger, rescope, materialize, self.root / "empty")
        rescope.assert_not_called()
        materialize.assert_not_called()

    def test_output_overwrite_is_refused(self):
        (base, ledger) = self.fixture()
        for name, directory in [("directory", True), ("file", False)]:
            with self.subTest(name=name):
                output = self.root / name
                if directory:
                    output.mkdir()
                    marker = output / "sentinel.json"
                else:
                    marker = output
                save(marker, dict(preserved=True))
                (rescope, materialize) = (Mock(), Mock())
                with self.assertRaises(FileExistsError):
                    repair(base, ledger, rescope, materialize, output)
                self.assertEqual(read(marker), dict(preserved=True))
                rescope.assert_not_called()
                materialize.assert_not_called()
                if directory:
                    self.assertEqual(list(output.iterdir()), [marker])

    def test_rescope_controls_final_count_not_a_new_count_heuristic(self):
        (base, ledger) = self.fixture()
        (rescope, materialize, calls) = self.callbacks(ledger, count_all=False)
        (result, fresh) = repair(
            base, ledger, rescope, materialize, self.root / "scope"
        )
        self.assertEqual(calls, ["rescope", "materialize"])
        self.assertEqual(result["N_all"], 1)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["N_main"], 0)
        self.assertEqual(fresh["current_assignment"]["count"], 0)
        self.assertEqual(read(self.root / "scope" / "REPAIR.json")["after"], 0)

    def test_raw_observation_geometry_and_features_cannot_change(self):
        fields = (
            "frame",
            "box",
            "pose",
            "raw_box",
            "raw_pose",
            "visible_region",
            "effective_feature",
        )
        for field in fields:
            with self.subTest(field=field):
                (base, ledger) = self.fixture()
                before = copy.deepcopy((base, ledger))
                (rescope, materialize, _) = self.callbacks(ledger)

                def corrupt(result):
                    fresh = materialize(result)
                    fresh["observations"][0][field] = "changed"
                    return fresh

                with self.assertRaises(AssertionError):
                    repair(base, ledger, rescope, corrupt, self.root / field)
                self.assertEqual((base, ledger), before)
                self.assertFalse((self.root / field / "result.json").exists())

    def test_raw_ids_candidates_and_feature_freshness_are_checked(self):
        for case in ("missing_id", "duplicate_id", "raw_candidates", "needs_refresh"):
            with self.subTest(case=case):
                (base, ledger) = self.fixture()
                (rescope, materialize, _) = self.callbacks(ledger)

                def corrupt(result):
                    fresh = materialize(result)
                    if case == "missing_id":
                        fresh["observations"].pop()
                    elif case == "duplicate_id":
                        fresh["observations"].append(
                            copy.deepcopy(fresh["observations"][0])
                        )
                    elif case == "raw_candidates":
                        fresh["raw_candidates"].pop()
                    else:
                        fresh["feature_receipt"]["states"]["needs_refresh"] = 1
                    return fresh

                with self.assertRaises(AssertionError):
                    repair(base, ledger, rescope, corrupt, self.root / case)

    def test_materializer_requires_ledger_not_legacy_tuple(self):
        (base, ledger) = self.fixture()
        (rescope, materialize, _) = self.callbacks(ledger)
        with self.assertRaisesRegex(ValueError, "fresh ledger, not a tuple"):
            repair(
                base,
                ledger,
                rescope,
                lambda result: (materialize(result), {}),
                self.root / "tuple",
            )


if __name__ == "__main__":
    unittest.main()
