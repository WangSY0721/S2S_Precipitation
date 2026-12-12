"""Check strict initialization-time sampling of all five climate indices."""
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy

climate = runpy.run_path(str(Path(__file__).parent / "data" / "climate_indices.py"))
CLIMATE_INDEX_NAMES = climate["CLIMATE_INDEX_NAMES"]
LEGACY_CLIMATE_INDEX_NAMES = climate["LEGACY_CLIMATE_INDEX_NAMES"]
ClimateIndexReader = climate["ClimateIndexReader"]
_read_oisst = climate["_read_oisst"]


def main():
    assert len(CLIMATE_INDEX_NAMES) == 5
    workspace = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=workspace) as directory:
        root = Path(directory)
        root.resolve().relative_to(workspace)
        mjo = root / "MJO"
        mjo.mkdir()
        (mjo / "RMM.NCEP.variable.2004.txt").write_text(
            "1.0 2.0\n" * 366, encoding="utf-8")
        enso = root / "nino34.csv"
        enso.write_text(
            "Date,Nino34_SSTA\n"
            "2003-12-15,0.3\n2004-01-15,0.6\n2004-02-15,0.9\n",
            encoding="utf-8")
        oisst = root / "weekly.csv"
        oisst.write_text(
            "time,iod,iobm_index,n_observations,complete_week\n"
            "2003-09-15,-0.3,0.0,7,True\n"
            "2003-10-15,-0.2,0.0,7,True\n"
            "2003-11-15,-0.1,0.0,7,True\n"
            "2004-03-15,0.0,0.2,7,True\n"
            "2004-04-15,0.0,0.4,6,False\n",
            encoding="utf-8")
        reader = ClimateIndexReader(
            enso_path=str(enso), mjo_dir=str(mjo), oisst_path=str(oisst),
            include_indian_ocean=True)
        assert not reader.has_values_before("20040401")
        assert reader.has_values_before("20040501")
        values = reader.values_before("20040501")
        assert values[:2] == (1., 2.)
        assert abs(values[2]-.6) < 1e-6
        assert abs(values[3]+.2) < 1e-6
        assert abs(values[4]-.3) < 1e-6
        assert _read_oisst(str(oisst))["20040415"] == (0., .4)
        legacy = ClimateIndexReader(enso_path=str(enso), mjo_dir=str(mjo))
        assert len(LEGACY_CLIMATE_INDEX_NAMES) == 3
        assert abs(legacy.values_before("20040501")[2]-.6) < 1e-6
    print("CLIMATE INDEX CHECK PASSED: winter ENSO, prior-autumn IOD, "
          "spring IOBM, strict prior dates")


if __name__ == "__main__":
    main()
