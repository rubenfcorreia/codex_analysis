from pathlib import Path


def test_soma_poster_root_follows_configured_analysis_workspace():
    from analysis.soma_bouton_pipeline.soma_bouton_pipeline import _soma_poster_ready_root

    raw_repo = Path("/home/rubencorreia/data/Repository")
    config = {"result_root": "/home/rubencorreia/code/codex_analysis/results/soma_bouton_pipeline/analysis/default"}
    assert _soma_poster_ready_root(config, raw_repo) == Path(
        "/home/rubencorreia/code/codex_analysis/results/poster_ready/soma_bouton_pipeline"
    )


def test_soma_poster_root_honours_explicit_override(tmp_path):
    from analysis.soma_bouton_pipeline.soma_bouton_pipeline import _soma_poster_ready_root

    assert _soma_poster_ready_root({"poster_ready_output_root": str(tmp_path / "poster")}, Path("/raw")) == tmp_path / "poster"
