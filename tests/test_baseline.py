from lora_finetune.baseline import dictionary_predictions


def test_dictionary_baseline_matches_whole_words_and_tunes_on_val():
    train = [("python", {"python"})] * 3 + [("java", {"java"})] * 3 + [("team", {"team"})]
    val = [("python team", {"python"})]
    test = [("javascript and python on a team", {"python"})]
    preds, min_count = dictionary_predictions(train, val, test, min_counts=(1, 2))
    # "java" must not match inside "javascript"; the one-off "team" label is cut by val tuning.
    assert preds == [{"python"}]
    assert min_count == 2
