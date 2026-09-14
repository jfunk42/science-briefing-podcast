from science_briefing_podcast.cli import WORDS_FOR_TWENTY_MINUTES


def test_twenty_minute_target_is_reasonable():
    assert WORDS_FOR_TWENTY_MINUTES == 2600
