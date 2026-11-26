from navsim.planning.script.prepare_drivor_goal_nft_pools import (
    E5_GENERATOR_SHA256, ENDPOINT_REPLAY_GENERATOR_SHA256, matches_saved_manifest,
)


def test_pool_reuse_requires_exact_identity_and_ordered_tokens():
    tokens = ["a", "b"]
    legacy = dict(seed=0, generator_sha256=E5_GENERATOR_SHA256, scoring_sha256="scorer",
                  checkpoint_sha256="weights", token_sha256="token_digest", scene_count=2)
    saved = dict(identity=legacy.copy(), tokens=tokens.copy())
    current = {**legacy, "generator_sha256": ENDPOINT_REPLAY_GENERATOR_SHA256}
    assert matches_saved_manifest(saved, legacy, tokens)
    assert matches_saved_manifest(saved, current, tokens)
    assert saved["identity"] == legacy
    assert not matches_saved_manifest(saved, current, list(reversed(tokens)))
    for key in current:
        assert not matches_saved_manifest(saved, {**current, key: "different"}, tokens)
    assert not matches_saved_manifest(saved, {**current, "new_field": True}, tokens)
    unknown = {**saved, "identity": {**legacy, "generator_sha256": "unknown_old"}}
    assert not matches_saved_manifest(unknown, current, tokens)
    assert not matches_saved_manifest(dict(identity=current, tokens=tokens), legacy, tokens)
