-- Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
-- Made-up support chat, one row per user message and bot reply (selfhost/connectors/turn_pairs.py).
-- Read with last_cutoff 2026-01-05 08:40 UTC and cutoff 10:40 UTC. chat-ongoing is still going on by the real clock.
-- Every name, number and address is invented.
DROP TABLE IF EXISTS support_chat_turns;
CREATE TABLE support_chat_turns (
    id           integer PRIMARY KEY,
    session_id   text        NOT NULL,
    user_message text        NOT NULL DEFAULT '',
    bot_response text        NOT NULL DEFAULT '',
    is_sent      boolean     NOT NULL DEFAULT true,
    event_time   timestamptz NOT NULL
);
INSERT INTO support_chat_turns (id, session_id, user_message, bot_response, event_time) VALUES
    (1,  'chat-normal',    'Where is my parcel?',          'It left the warehouse this morning.',        '2026-01-05 09:00:00+00'),
    (2,  'chat-normal',    'When will it arrive?',         'By Thursday.',                               '2026-01-05 09:02:00+00'),
    (3,  'chat-multi',     'Can I change the address?',    E'Yes, you can.\n\nWhat is the new address?', '2026-01-05 09:10:00+00'),
    (4,  'chat-backtoback', 'Hello',                       '',                                           '2026-01-05 09:20:00+00'),
    (5,  'chat-backtoback', 'Is someone there?',               'Yes, how can I help?',                       '2026-01-05 09:21:00+00'),
    (6,  'chat-opened',    '(bot-initiated)',              'Do you still need help with your return?',   '2026-01-05 09:30:00+00'),
    (7,  'chat-handoff',   'I want to talk to a person.',  E'I will bring one in.\n\n(live agent) Hello, this is support.\n\nOne moment please.', '2026-01-05 09:40:00+00'),
    (8,  'chat-handoff',   '(Live Agent)',                 'Your refund is on its way.',                 '2026-01-05 09:45:00+00'),
    (9,  'chat-private',   'My card is 5555 5555 5555 4444, call me on 9012387654.', 'Please do not share card numbers here.', '2026-01-05 10:00:00+00'),
    (10, 'chat-straddle',  'My order is late.',            'Let me look.',                               '2026-01-05 08:30:00+00'),
    (11, 'chat-straddle',  'Any news?',                    'It ships today.',                            '2026-01-05 08:50:00+00'),
    (12, 'chat-ongoing',   'Is the shop open?',            'Until six.',                                 now() - interval '30 minutes'),
    (13, 'chat-ongoing',   'And on Sunday?',               'Ten to four.',                               now() - interval '2 minutes'),
    (14, 'chat-earlier',   'Thanks for yesterday.',        'You are welcome.',                           '2026-01-05 08:00:00+00');
