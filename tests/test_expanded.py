import json
import threading
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from measureaccord.api import Server
from measureaccord.metrology import PRECISION


def sixty(function):
    def wrapped(*args, **kwargs):
        with localcontext(prec=PRECISION):
            return function(*args, **kwargs)
    return wrapped


PERIOD = {"from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z"}
AT = "2026-06-02T00:00:00Z"


class ExpandedUncertaintyScenarios(unittest.TestCase):
    def setUp(self):
        self.temp_dir = None
        import tempfile
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "catalog.sqlite"
        self.start()

    def start(self):
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.stop, self.server, self.thread)

    @staticmethod
    def stop(server, thread):
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()

    def call(self, route, body=None, raw=None):
        data = json.dumps(body).encode("utf-8") if body is not None else raw
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(f"http://127.0.0.1:{self.server.server_port}/{route}", data, headers)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def preview(self, **query):
        status, result = self.call("assessments/preview", query)
        self.assertEqual(status, 200)
        return result

    def issue(self, **query):
        status, result = self.call("proofs", query)
        self.assertEqual(status, 201)
        return result

    def lab(self, lab_id="lab"):
        status, _ = self.call("labs", {"id": lab_id, "name": f"Lab {lab_id}"})
        self.assertEqual(status, 201)

    @sixty
    def test_each_source_restores_with_its_own_coverage_factor_then_combines(self):
        self.lab()
        self.assertEqual(self.call("instruments", {
            "id": "probe", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        self.assertEqual(self.call("instruments", {
            "id": "gauge", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        # First certificate: U=0.30 mm with k=2 -> standard 0.15 mm.
        self.assertEqual(self.call("certificates", {
            "id": "C1", "source": "probe", "target": "gauge", "issuer": "lab",
            "input_unit": "mm", "output_unit": "mm", "min": "0", "max": "100",
            "scale": "1", "offset": "0",
            "expanded_uncertainty": "0.30", "coverage_factor": "2", **PERIOD})[0], 201)
        # Second instrument and certificate with a different factor: U=0.30 mm, k=3
        # -> standard 0.10 mm, proving each source keeps its own factor.
        self.assertEqual(self.call("instruments", {
            "id": "block", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        self.assertEqual(self.call("certificates", {
            "id": "C2", "source": "gauge", "target": "block", "issuer": "lab",
            "input_unit": "mm", "output_unit": "mm", "min": "0", "max": "100",
            "scale": "1", "offset": "0",
            "expanded_uncertainty": "0.30", "coverage_factor": "3", **PERIOD})[0], 201)
        # Reading itself is an expanded statement: U=0.20 mm, k=2 -> 0.10 mm.
        self.assertEqual(self.call("readings", {
            "id": "r1", "instrument": "probe", "unit": "mm", "value": "50",
            "expanded_uncertainty": "0.20", "coverage_factor": "2",
            "observed_at": "2026-06-01T00:00:00Z"})[0], 201)

        result = self.preview(reading="r1", target="block", acceptor="lab", at=AT)
        self.assertEqual(result["status"], "UNIQUE_PATH")

        observed = result["observed"]
        self.assertEqual(observed["standard_uncertainty"], "0.00010")
        basis = observed["uncertainty_basis"]
        self.assertEqual(basis["stated_uncertainty"], "0.20")
        self.assertEqual(basis["stated_unit"], "mm")
        self.assertEqual(basis["coverage_factor"], "2")
        self.assertEqual(basis["canonical_expanded_uncertainty"], "0.00020")
        self.assertEqual(basis["canonical_standard_uncertainty"], "0.00010")
        self.assertEqual(basis["rule"], "expanded_uncertainty_divided_by_coverage_factor")

        steps = result["paths"][0]["steps"]
        first, second = steps
        # Step one restores 0.15 mm and combines with the reading's 0.10 mm.
        self.assertEqual(first["output"]["uncertainty_basis"]["coverage_factor"], "2")
        self.assertEqual(
            first["output"]["uncertainty_basis"]["canonical_standard_uncertainty"], "0.00015")
        expected_after_c1 = (Decimal("0.00010") ** 2 + Decimal("0.00015") ** 2).sqrt()
        self.assertEqual(Decimal(first["output"]["standard_uncertainty"]), expected_after_c1)
        self.assertEqual(first["output"]["uncertainty_basis"]["combined_standard_uncertainty"],
                         format(expected_after_c1, "f"))
        # Step two uses the other certificate's factor k=3 -> 0.10 mm standard.
        self.assertEqual(second["output"]["uncertainty_basis"]["coverage_factor"], "3")
        self.assertEqual(
            second["output"]["uncertainty_basis"]["canonical_standard_uncertainty"], "0.00010")
        expected_final = (expected_after_c1 ** 2 + Decimal("0.00010") ** 2).sqrt()
        self.assertEqual(Decimal(second["output"]["standard_uncertainty"]), expected_final)

        proof = self.issue(reading="r1", target="block", acceptor="lab", at=AT)
        self.assertEqual(proof["assessment"], result)
        status, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["valid"])

    def test_unit_scaling_applies_after_factor_division(self):
        self.lab()
        # Reading stated in cm with an expanded uncertainty; canonical unit is m.
        self.assertEqual(self.call("instruments", {
            "id": "caliper", "lab": "lab", "unit": "cm", "min": "0", "max": "10"})[0], 201)
        self.assertEqual(self.call("readings", {
            "id": "r-cm", "instrument": "caliper", "unit": "cm", "value": "5",
            "expanded_uncertainty": "0.30", "coverage_factor": "2",
            "observed_at": "2026-06-01T00:00:00Z"})[0], 201)
        result = self.preview(reading="r-cm", target="caliper", acceptor="lab", at=AT)
        # 0.30 cm / 2 = 0.15 cm = 0.0015 m.
        self.assertEqual(result["observed"]["standard_uncertainty"], "0.0015")
        self.assertEqual(
            result["observed"]["uncertainty_basis"]["canonical_expanded_uncertainty"], "0.0030")
        self.assertEqual(result["status"], "UNIQUE_PATH")

    def test_legacy_records_keep_their_exact_evidence_shape(self):
        self.lab()
        self.assertEqual(self.call("instruments", {
            "id": "probe", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        self.assertEqual(self.call("instruments", {
            "id": "gauge", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        self.assertEqual(self.call("certificates", {
            "id": "C1", "source": "probe", "target": "gauge", "issuer": "lab",
            "input_unit": "mm", "output_unit": "mm", "min": "0", "max": "100",
            "scale": "1", "offset": "0", "standard_uncertainty": "0.15",
            **PERIOD})[0], 201)
        self.assertEqual(self.call("readings", {
            "id": "legacy-r", "instrument": "probe", "unit": "mm", "value": "50",
            "standard_uncertainty": "0.10",
            "observed_at": "2026-06-01T00:00:00Z"})[0], 201)
        result = self.preview(reading="legacy-r", target="gauge", acceptor="lab", at=AT)
        self.assertEqual(set(result["observed"]),
                         {"value", "standard_uncertainty", "min", "max"})
        self.assertEqual(set(result["paths"][0]["steps"][0]["output"]),
                         {"value", "standard_uncertainty", "min", "max"})
        self.assertEqual(result["observed"]["standard_uncertainty"], "0.00010")

    def test_invalid_uncertainty_shapes_are_rejected(self):
        self.lab()
        self.assertEqual(self.call("instruments", {
            "id": "probe", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        good_reading = {"id": "bad", "instrument": "probe", "unit": "mm", "value": "50",
                        "observed_at": "2026-06-01T00:00:00Z"}
        for body in (
            {**good_reading, "standard_uncertainty": "0.1",
             "expanded_uncertainty": "0.2", "coverage_factor": "2"},
            {**good_reading, "expanded_uncertainty": "0.2"},
            {**good_reading, "coverage_factor": "2"},
            {**good_reading, "expanded_uncertainty": "0.2", "coverage_factor": "0"},
            {**good_reading, "expanded_uncertainty": "0.2", "coverage_factor": "-2"},
            {**good_reading, "expanded_uncertainty": "-0.2", "coverage_factor": "2"},
            {**good_reading, "standard_uncertainty": "0.1", "coverage_factor": "2"},
        ):
            self.assertEqual(self.call("readings", body)[0], 400, body)

        self.assertEqual(self.call("instruments", {
            "id": "gauge", "lab": "lab", "unit": "mm", "min": "0", "max": "100"})[0], 201)
        good_cert = {"id": "bad-cert", "source": "probe", "target": "gauge", "issuer": "lab",
                     "input_unit": "mm", "output_unit": "mm", "min": "0", "max": "100",
                     "scale": "1", "offset": "0", **PERIOD}
        for body in (
            {**good_cert, "standard_uncertainty": "0.1",
             "expanded_uncertainty": "0.2", "coverage_factor": "2"},
            {**good_cert, "expanded_uncertainty": "0.2"},
            {**good_cert, "coverage_factor": "2"},
            {**good_cert, "expanded_uncertainty": "0.2", "coverage_factor": "0"},
            {**good_cert, "expanded_uncertainty": "0.2", "coverage_factor": "-1"},
        ):
            self.assertEqual(self.call("certificates", body)[0], 400, body)

    @sixty
    def test_unrounded_division_decides_a_boundary_that_display_rounding_would_flip(self):
        self.lab()
        # Edge placed between the exact envelope edge and its rounded-up counterpart:
        # U=0.001 mm with k=6 gives u=0.00016666... mm (non-terminating). Rounded at
        # seven decimals it becomes 0.0000002 mm, which would cross the range edge.
        edge_m = Decimal("0.0500001668")
        self.assertEqual(self.call("instruments", {
            "id": "probe", "lab": "lab", "unit": "mm", "min": "0",
            "max": "50.0001668"})[0], 201)
        self.assertEqual(self.call("readings", {
            "id": "tight", "instrument": "probe", "unit": "mm", "value": "50",
            "expanded_uncertainty": "0.001", "coverage_factor": "6",
            "observed_at": "2026-06-01T00:00:00Z"})[0], 201)
        exact_standard = Decimal("0.001") * Decimal("0.001") / Decimal("6")
        result = self.preview(reading="tight", target="probe", acceptor="lab", at=AT)
        self.assertEqual(result["status"], "UNIQUE_PATH")
        observed = result["observed"]
        self.assertEqual(Decimal(observed["standard_uncertainty"]), exact_standard)
        self.assertEqual(
            Decimal(observed["uncertainty_basis"]["canonical_standard_uncertainty"]),
            exact_standard)
        # The exact envelope fits the edge; the rounded-up envelope would not.
        self.assertLessEqual(Decimal(observed["max"]), edge_m)
        self.assertGreater(Decimal("0.05") + Decimal("0.000000167"), edge_m)
        # Rounding the standard uncertainty at seven decimals crosses the range edge,
        # demonstrating why decisions use the unrounded restoration.
        rounded_uncertainty = exact_standard.quantize(Decimal("0.0000001"))
        self.assertEqual(rounded_uncertainty, Decimal("0.0000002"))
        self.assertGreater(Decimal("0.05") + rounded_uncertainty, edge_m)
        # And an envelope genuinely beyond the edge is rejected on full precision too.
        self.assertEqual(self.call("readings", {
            "id": "over", "instrument": "probe", "unit": "mm", "value": "50",
            "standard_uncertainty": "0.0002",
            "observed_at": "2026-06-01T00:00:00Z"})[0], 201)
        rejected = self.preview(reading="over", target="probe", acceptor="lab", at=AT)
        self.assertEqual(rejected["status"], "NO_EVIDENCE")
        self.assertEqual(rejected["reason"], "source_range_exceeded")

    def test_display_equal_readings_on_opposite_range_sides_keep_distinct_proofs(self):
        self.lab()
        self.assertEqual(self.call("instruments", {
            "id": "probe", "lab": "lab", "unit": "mm", "min": "0",
            "max": "50"})[0], 201)
        # Both readings round to the same displayed 50.00 mm at two decimals, but one
        # sits inside the range and the other beyond it. Expanded statements keep the
        # full-precision restoration inside the proof.
        common = {"instrument": "probe", "unit": "mm",
                  "expanded_uncertainty": "0.000002", "coverage_factor": "2",
                  "observed_at": "2026-06-01T00:00:00Z"}
        self.assertEqual(self.call("readings",
                                   {"id": "inside", "value": "49.99999", **common})[0], 201)
        self.assertEqual(self.call("readings",
                                   {"id": "outside", "value": "50.00001", **common})[0], 201)

        inside = self.preview(reading="inside", target="probe", acceptor="lab", at=AT)
        outside = self.preview(reading="outside", target="probe", acceptor="lab", at=AT)
        # A two-decimal display in metres cannot tell the values apart.
        def display(result):
            return Decimal(result["observed"]["value"]).quantize(Decimal("0.01"))
        self.assertEqual(display(inside), display(outside))
        # Their full-precision values and their qualifications still differ.
        self.assertNotEqual(inside["observed"]["value"], outside["observed"]["value"])
        self.assertEqual(inside["status"], "UNIQUE_PATH")
        self.assertEqual(outside["status"], "NO_EVIDENCE")
        self.assertEqual(outside["reason"], "source_range_exceeded")

        inside_proof = self.issue(reading="inside", target="probe", acceptor="lab", at=AT)
        outside_proof = self.issue(reading="outside", target="probe", acceptor="lab", at=AT)
        self.assertNotEqual(inside_proof["id"], outside_proof["id"])

        # Reopen the catalog, as the HTTP contract does for long-lived proofs.
        self.stop(self.server, self.thread)
        self.start()
        for proof, status in ((inside_proof, "UNIQUE_PATH"),
                              (outside_proof, "NO_EVIDENCE")):
            stored_status, stored = self.call(f"proofs/{proof['id']}")
            self.assertEqual(stored_status, 200)
            self.assertEqual(stored["assessment"]["status"], status)
            verify_status, verified = self.call(f"proofs/{proof['id']}/verify")
            self.assertEqual(verify_status, 200)
            self.assertTrue(verified["valid"])
            self.assertTrue(verified["replay_matches"])


if __name__ == "__main__":
    unittest.main()
