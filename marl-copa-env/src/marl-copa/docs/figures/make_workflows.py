"""Workflow diagrams of DyCon v4, DyCon v5, DyCon_Mag1, DyCon_Umbra1 (user, 2026-12-11) and DyCon v4.2 (2026-12-16).

Same style as the earlier method figures (g_copa / f_magnet_pipeline): SVG boxes, orange = the agent's own modules,
violet = knowledge (map), green = radio / agreement, blue = training-only (centralised), grey = environment.
Writes ``workflow_<name>.svg`` / ``.html`` and renders ``workflow_<name>.png`` with headless Chrome (host).

    python3 docs/figures/make_workflows.py [--out DIR]
"""
import argparse
import html
import shutil
import subprocess
from pathlib import Path

O, B, G, V, K, R = '#ff6600', '#2f6fb3', '#2f9e57', '#7b5cc4', '#8a8a8a', '#c0392b'
FILL = {O: '#fff1e6', B: '#eef3fa', G: '#eaf6ee', V: '#f3effb', K: '#f4f4f4', R: '#fdecea'}
W, H = 980, 640


class Fig:
    def __init__(self, title, colour=O, w=W, h=H):
        self.parts = []
        self.title, self.colour = title, colour
        self.w, self.h = w, h

    def box(self, x, y, w, h, title, lines=(), c=O, solid=False, dashed=False, fs=10.5):
        fill = c if solid else FILL[c]
        tc, sc = ('#fff', '#fff') if solid else ('#1f1f1f', '#4a4a4a')
        dash = ' stroke-dasharray="5,3"' if dashed else ''
        self.parts.append('<rect x="%g" y="%g" width="%g" height="%g" rx="6" fill="%s" stroke="%s" stroke-width="1.4"%s/>'
                          % (x, y, w, h, fill, c, dash))
        n = len(lines)
        ty = y + h / 2 - (n * 10.5) / 2 + (3 if n else 4)
        self.parts.append('<text x="%g" y="%g" font-size="%g" text-anchor="middle" font-weight="600" fill="%s">%s</text>'
                          % (x + w / 2, ty, fs, tc, html.escape(title)))
        for k, line in enumerate(lines):
            self.parts.append('<text x="%g" y="%g" font-size="8.6" text-anchor="middle" fill="%s">%s</text>'
                              % (x + w / 2, ty + 12 + 10.5 * k, sc, html.escape(line)))

    def frame(self, x, y, w, h, label, c, dashed=True):
        dash = ' stroke-dasharray="6,4"' if dashed else ''
        self.parts.append('<rect x="%g" y="%g" width="%g" height="%g" rx="9" fill="none" stroke="%s" stroke-width="1.2"%s/>'
                          % (x, y, w, h, c, dash))
        self.parts.append('<text x="%g" y="%g" font-size="9.5" font-weight="700" fill="%s">%s</text>'
                          % (x + 8, y + 14, c, html.escape(label)))

    def arrow(self, pts, c='#4a4a4a', label=None, lx=None, ly=None, dashed=False):
        mk = {O: 'ahO', B: 'ahB', G: 'ahG', V: 'ahV', R: 'ahR'}.get(c, 'ah')
        dash = ' stroke-dasharray="4,3"' if dashed else ''
        self.parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.3"%s marker-end="url(#%s)"/>'
                          % (' '.join('%g,%g' % p for p in pts), c, dash, mk))
        if label:
            x = lx if lx is not None else (pts[0][0] + pts[-1][0]) / 2 + 4
            y = ly if ly is not None else (pts[0][1] + pts[-1][1]) / 2 - 4
            self.parts.append('<text x="%g" y="%g" font-size="8.6" fill="%s">%s</text>' % (x, y, c, html.escape(label)))

    def note(self, x, y, lines, c='#4a4a4a', fs=9, bold=False):
        for k, line in enumerate(lines):
            self.parts.append('<text x="%g" y="%g" font-size="%g" fill="%s"%s>%s</text>'
                              % (x, y + 12 * k, fs, c, ' font-weight="600"' if bold else '', html.escape(line)))

    def svg(self):
        defs = ''.join('<marker id="%s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                       'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker>' % (i, c)
                       for i, c in (('ah', '#4a4a4a'), ('ahO', O), ('ahB', B), ('ahG', G), ('ahV', V), ('ahR', R)))
        head = ('<text x="16" y="24" font-size="13" font-weight="700" fill="%s">%s</text>'
                % (self.colour, html.escape(self.title)))
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" '
                'font-family="Inter, Helvetica, Arial, sans-serif"><defs>%s</defs>'
                '<rect width="100%%" height="100%%" fill="#fff"/>%s%s</svg>') % (self.w, self.h, self.w, defs, head,
                                                                                ''.join(self.parts))


def enc_to_gru(f, y_gru):
    """Encoder output e_i to the GRU, routed beside the map box."""
    f.arrow([(160, 186), (160, 198), (182, 198), (182, y_gru - 14), (95, y_gru - 14), (95, y_gru - 2)], label='e_i',
            lx=186, ly=y_gru - 20)


def common_front(f, enc_lines=('MHA over own, teammates,', 'landmarks; c_i not input (v4)')):
    """Environment, encoder and map (shared by the four figures)."""
    f.box(20, 52, 150, 50, 'environment (MPE)', ['own view o_i (radius 0.1 L), c_i', 'radio links (K rounds)'], K)
    f.box(20, 130, 150, 56, 'encoder', list(enc_lines), O)
    f.box(20, 214, 150, 66, 'knowledge: map M_i', ['8 slots (info, present, x, y, age)', 'observe own view;',
                                                   'invader predicted 1 step'], V)
    f.arrow([(95, 102), (95, 128)])
    f.arrow([(60, 102), (60, 112), (8, 112), (8, 247), (18, 247)], V)


def v4():
    f = Fig('DyCon v4 - one decision step of agent i (explicit jobs, hand-coded target matching)')
    common_front(f)
    f.frame(195, 40, 560, 290, 'radio: K = 3 consensus rounds per step (links, drops, delay 0-2)', G)
    f.box(215, 64, 160, 60, 'proposal  g_ijt', ['s(e_i, c_j, f_ijt), 12 job features', 'warm start:',
                                                'L0 = 0.7 L_prev + 0.3 g'], O)
    f.box(395, 64, 165, 60, 'message of agent i', ['(id, c_i, psi_i = [own pos; held;', 'whole map] (46),',
                                                   'held plan rows L_i[j])'], G)
    f.box(580, 64, 160, 60, 'per-row averaging', ['L_i[j] <- (1-eps) L_i[j] +', 'eps sum_l w_il L_l[j]',
                                                  '(attention over [c_l; psi_l])'], G)
    f.box(215, 150, 160, 50, 'map merge', ['freshest entry wins per slot', '(relay = store-and-forward)'], V)
    f.box(395, 150, 165, 50, 'plan copy P_i', ['masked softmax(L_i[j] / T_r)', '5 named jobs x N rows'], G)
    f.box(580, 150, 160, 50, 'own job  z_i = P_i[i]', ['harvest R/G/B, intercept, scout', 'availability rules'], O)
    f.arrow([(375, 94), (393, 94)], G)
    f.arrow([(560, 94), (578, 94)], G)
    f.arrow([(412, 124), (412, 136), (295, 136), (295, 148)], V, 'psi', 340, 133)
    f.arrow([(660, 124), (660, 138), (477, 138), (477, 148)], G, 'after K rounds', 520, 133)
    f.arrow([(560, 175), (578, 175)], O)
    f.arrow([(660, 200), (660, 228)], O)
    f.arrow([(170, 158), (213, 94)])
    f.arrow([(170, 247), (200, 247), (200, 175), (213, 175)], V)
    f.box(215, 230, 525, 80, 'decode_targets (hand-coded, deterministic)',
          ['harvest t: agents agreed on t matched to the present resources of colour t by greedy NEAREST PAIRS',
           '(distinct targets: same-target pairs 18 %); carrying -> home;   intercept: invader 1 step ahead;',
           'scout: evenly spaced points on the ring r = 0.7;   tau_i = [target - p_i, |.|, known, age / 10]'], O, solid=True)
    f.arrow([(660, 200), (660, 228)], O)
    f.arrow([(170, 158), (213, 94)])
    f.arrow([(170, 247), (393, 175)], V)
    f.box(20, 360, 150, 60, 'GRU memory', ['h_i = GRU([e_i; a_prev; z_prev])', 'carried all episode'], O)
    f.box(215, 360, 250, 60, 'Q-head', ['Q_i(a) = MLP([h_i; z_i; tau_i])', '5 forces, epsilon-greedy'], O, solid=True)
    f.box(500, 360, 240, 60, 'action', ['force a_i in {none, -x, +x, -y, +y}', 'Q reads no message directly'], K)
    enc_to_gru(f, 360)
    f.arrow([(170, 390), (213, 390)])
    f.arrow([(477, 310), (477, 330), (340, 330), (340, 358)], O, 'tau_i, z_i', 350, 344)
    f.arrow([(465, 390), (498, 390)])
    f.frame(20, 450, 940, 170, 'TRAINING ONLY (centralised, in the simulator)', B)
    f.box(40, 478, 200, 60, 'replay windows', ['5 steps, carried state at the', 'window start, re-run with grads'], B, dashed=True)
    f.box(270, 478, 220, 60, 'COPA A-QMIX mixer (unchanged)', ['Q_tot = f_state(Q_1 .. Q_n)', 'monotone; TD target network'], B, dashed=True)
    f.box(520, 478, 420, 60, 'losses', ['L = L_TD + 0.01 L_acc (copies agree) + 0.001 L_MI + 0.01 L_coh',
                                        '+ 0.1 L_job: CE(own row, softmax_t max_a Q([h; z; tau_t]))  (value-guided job)'], B, dashed=True)
    f.arrow([(240, 508), (268, 508)], B)
    f.arrow([(490, 508), (518, 508)], B)
    f.note(40, 560, ['Knock-outs on trained v4: tau = 0 -> -4.9, z uniform -> -0.1 (S5, 6 seeds). Without the plan in training',
                     '(noplanQ) S5 drops 134 -> 115: the plan matters mainly as a training signal / scaffold.'], B)
    return f


def v5():
    f = Fig('DyCon v5 - v4 without task-specific jobs (EB: entity jobs / FL: fully latent jobs)')
    common_front(f)
    f.frame(195, 40, 560, 200, 'radio: K = 3 consensus rounds (unchanged from v4)', G)
    f.box(215, 64, 160, 66, 'proposal  g_ijt (generic)', ['EB: 15 slot features', '(distance, age, present, slot id, held)',
                                                          'FL: job one-hot + held + position'], O)
    f.box(395, 64, 165, 66, 'message (as v4)', ['(id, c_i, psi_i (46),', 'held rows L_i[j])', 'EB 8 / FL 5 columns'], G)
    f.box(580, 64, 160, 66, 'per-row averaging', ['attention, warm start 0.7', '(unchanged)'], G)
    f.box(215, 160, 160, 50, 'map merge', ['freshest wins (unchanged)'], V)
    f.box(395, 160, 165, 50, 'plan copy P_i', ['EB: 8 jobs = map slots', 'FL: 5 unnamed jobs'], G)
    f.box(580, 160, 160, 50, 'own job  z_i = P_i[i]', ['EB: slot present in own map', 'FL: always available'], O)
    f.arrow([(375, 97), (393, 97)], G)
    f.arrow([(560, 97), (578, 97)], G)
    f.arrow([(412, 130), (412, 144), (295, 144), (295, 158)], V)
    f.arrow([(660, 130), (660, 146), (477, 146), (477, 158)], G)
    f.arrow([(560, 185), (578, 185)], O)
    f.arrow([(170, 158), (213, 97)])
    f.arrow([(170, 247), (200, 247), (200, 185), (213, 185)], V)
    f.box(215, 262, 525, 70, 'job -> target, per agent, NO matching between agents',
          ['EB: target = the chosen slot\'s position in the own map',
           'FL: pointer decoder s_itk = W_q[e_i; emb_t] . W_k[map entry k] (hard argmax, straight-through)',
           'tau_i = [target - p_i, |.|, known, age / 10]   (same as v4)'], O, solid=True)
    f.arrow([(660, 210), (660, 260)], O)
    f.box(770, 262, 190, 70, 'open problem 3', ['same-target pairs (not carrying):', 'FL 62 %, EB 53 %, v4 18 %',
                                                 '-> explicit allocation needed'], R)
    f.box(20, 372, 150, 56, 'GRU memory', ['h_i = GRU([e_i; a_prev; z_prev])'], O)
    f.box(215, 372, 250, 56, 'Q-head (as v4)', ['Q_i(a) = MLP([h_i; z_i; tau_i])'], O, solid=True)
    f.box(500, 372, 240, 56, 'action', ['5 forces, epsilon-greedy'], K)
    enc_to_gru(f, 372)
    f.arrow([(170, 400), (213, 400)])
    f.arrow([(477, 332), (477, 352), (340, 352), (340, 370)], O)
    f.arrow([(465, 400), (498, 400)])
    f.frame(20, 456, 940, 164, 'TRAINING ONLY (unchanged from v4)', B)
    f.box(40, 484, 260, 56, 'COPA A-QMIX mixer + TD', ['5-step windows, target network'], B, dashed=True)
    f.box(330, 484, 610, 56, 'loss (same as v4)', ['L = L_TD + 0.01 L_acc + 0.001 L_MI + 0.01 L_coh + 0.1 L_job '
                                                   '(+ 0.01 L_target diagnostic); L_div, L_cap, balance off'], B, dashed=True)
    f.arrow([(300, 512), (328, 512)], B)
    f.note(40, 566, ['S5 (all seeds): v5 FL 140.2 (12 seeds), v5 EB 135.1 (6) vs v4 134.1 (12): not significant.',
                     'What changed vs v4: job set, availability, proposal features and decoding. Everything else is v4.'], B)
    return f


def mag1():
    f = Fig('DyCon_Mag1 (MAGNET) - one step of agent i: negotiated potential field, actions = field descent', V)
    common_front(f, ('o_i -> MHA (v5 encoder)', 'e_i'))
    f.frame(195, 40, 765, 300, 'radio: repeat for k = 1 .. K (negotiation rounds); psi = [v4 psi (46); u_i (8)]', G)
    f.box(215, 64, 170, 62, 'importance copy u_i[e]', ['proposal f_u(phi_ie) = 1 + tanh(MLP)', 'warm start 0.7 u_prev + 0.3 f_u',
                                                       '"how much e matters to the team"'], O)
    f.box(405, 64, 175, 62, 'importance averaging', ['u <- (1-eps) u + eps sum_l w_il,e u_l[e]', 'senders holding e;',
                                                     '+ eps_loc [e in view] (f_u - u)'], G)
    f.box(600, 64, 175, 62, 'claim rows L_i[j], j != i', ['v5 EB rows (8 map slots)', 'per-row attention averaging',
                                                         'P_i[j] = softmax(L_i[j] / T_r)'], G)
    f.box(795, 64, 150, 62, 'map merge', ['freshest wins (v4)'], V)
    f.box(215, 158, 170, 70, 'amplitudes a_ie', ['(prior + 15 tanh f_A(.)) u_ie', 'prior: 10 skill[col] + 1 if free,',
                                                'home 1 if carrying, invader 4'], O)
    f.box(405, 158, 175, 70, 'claim mass', ['eta sum_{j != i} rho_ij P_i[j, e]', 'rho_ij = sigmoid(f_rho(c_i, c_j,',
                                           'p_j - p_i, age)); eta = 1e-3 init'], G)
    f.box(600, 150, 345, 86, 'personal potential field Phi_i(x)', ['Phi_i(x) = sum_e (claim_ie - a_ie) kappa(|x - p_e|)',
                                                                   'kappa = multiquadric, sigma 0.05 / 0.30',
                                                                   'wells attract, the others\' claims repel'], O, solid=True)
    f.box(600, 262, 345, 56, 'own claim row from the field (every round)', ['L_i[i, e] = -Phi_i(p_e) / tau_f',
                                                                            'sent in the next round: the others\' claim mass'], O)
    f.arrow([(385, 95), (403, 95)], G)
    f.arrow([(300, 126), (300, 156)], O)
    f.arrow([(690, 126), (690, 136), (492, 136), (492, 156)], G)
    f.arrow([(300, 228), (300, 248), (588, 248), (588, 222), (598, 222)], O)
    f.arrow([(580, 186), (598, 186)], G)
    f.arrow([(772, 236), (772, 260)], O)
    f.arrow([(870, 126), (870, 148)], V, 'entity positions', 876, 142)
    f.arrow([(170, 247), (213, 193)], V)
    f.arrow([(170, 158), (213, 95)])
    f.box(20, 372, 150, 56, 'GRU memory', ['h = GRU([e; a_prev; z])', 'z = softmax(own row)'], O)
    f.box(215, 372, 300, 56, 'readout along the 5 forces', ['dPhi(a) = Phi(p + v t + 1/2 a_max t^2 u_a) - Phi(no force)',
                                                            'ballistic look-ahead (MPE inertia), t = 1 step'], O)
    f.box(545, 372, 250, 56, 'Q_i(a) = -beta dPhi_i(a) + rho(.)_a', ['residual rho([h; dPhi; c; hold; t_breach])',
                                                                     'starts at 0; Q reads no message'], O, solid=True)
    f.box(820, 372, 140, 56, 'action', ['5 forces, eps-greedy'], K)
    f.arrow([(772, 318), (772, 340), (365, 340), (365, 370)], O, 'Phi_i after K rounds', 380, 352)
    enc_to_gru(f, 372)
    f.arrow([(515, 400), (543, 400)])
    f.arrow([(170, 400), (200, 400), (200, 440), (670, 440), (670, 430)])
    f.arrow([(795, 400), (818, 400)])
    f.frame(20, 470, 940, 150, 'TRAINING ONLY', B)
    f.box(40, 498, 260, 56, 'COPA A-QMIX mixer + TD', ['unchanged; 5-step windows'], B, dashed=True)
    f.box(330, 498, 610, 56, 'loss', ['L = L_TD + 0.01 L_acc + 0.01 L_res (|rho|^2) + 0.1 L_int',
                                      'L_int = CE(softmax(own row), entity reached 12 steps later) - windows pushed 8 steps late'], B, dashed=True)
    f.arrow([(300, 526), (328, 526)], B)
    f.note(40, 578, ['Teammates reach the action ONLY through Phi. Message: 4 K (1 + 4 + 54 + 8 |S_i|) bytes (5.9 kB / step, N = 5).',
                     'Design: archive/mag/MAGNET_IMPLEMENTATION.md. Main arm only; M0 gate and ablations deferred.'], B)
    return f


def umbra1():
    f = Fig('DyCon_Umbra1 (UMBRA-lite V0) - agree on PRICES per entity, best-respond at the option level', G)
    common_front(f, ('o_i -> MHA (v4 encoder)', 'e_i'))
    f.frame(195, 40, 560, 196, 'radio: K = 3 rounds; psi = [v4 psi (46); prices (8)]  (no plan rows)', G)
    f.box(215, 64, 170, 62, 'Price-Student', ['lambda_i(k) = softplus(S([phi_ik; e_i]))', 'priced slots: 6 resources',
                                              '+ invader (known, present)'], O)
    f.box(405, 64, 165, 62, 'price averaging per slot', ['lambda_i(k) <- mean over i and', 'heard senders holding k',
                                                         '(equal weights)'], G)
    f.box(590, 64, 150, 62, 'map merge', ['freshest wins (v4)'], V)
    f.box(215, 152, 525, 66, '12 candidate targets (own map)', ['0 home (if carrying)   1-6 resources (known, present, free hands)',
                                                                '7 invader: earliest reachable INTERCEPT point before the breach',
                                                                '8-11 scout anchors on the ring r = 0.7 (always valid)'], O)
    f.arrow([(385, 95), (403, 95)], G)
    f.arrow([(570, 95), (588, 95)], V)
    f.arrow([(477, 126), (477, 150)], G)
    f.arrow([(665, 126), (665, 150)], V)
    f.arrow([(170, 158), (213, 95)])
    f.arrow([(170, 247), (213, 185)], V)
    f.box(20, 300, 150, 56, 'GRU memory', ['h = GRU([e; previous target])'], O)
    f.box(215, 262, 260, 70, 'entity-pointer Q', ['Q_i(e) = <W_q[h; c], W_k f(phi_ie)> / sqrt(d)', '+ b(phi_ie), 16 features / candidate',
                                                  '(type, colour, rel. pos, ETA, skill, age, price)'], O)
    f.box(495, 262, 245, 70, 'price-adjusted utility', ['u~_i(e) = Q_i(e) - lambda_i(e)', 'eps-greedy over VALID targets'], O, solid=True)
    f.box(770, 262, 190, 70, 'claim round (1 extra)', ['broadcast (target, u~);', 'contested: higher u~ keeps,', 'loser: best free target'], G)
    f.box(770, 360, 190, 60, 'navigator (scripted)', ['velocity matching at v_inf;', 'target -> one of 5 forces'], K)
    f.arrow([(477, 218), (477, 240), (345, 240), (345, 260)], O)
    f.arrow([(475, 297), (493, 297)])
    f.arrow([(740, 297), (768, 297)])
    f.arrow([(865, 332), (865, 358)], G)
    enc_to_gru(f, 300)
    f.arrow([(170, 328), (213, 310)])
    f.frame(20, 452, 940, 168, 'TRAINING ONLY (centralised)', B)
    f.box(40, 478, 210, 64, 'hindsight LP oracle', ['max sum u_ij x_ij (assignment LP,', 'true state, every window)',
                                                    '-> item prices p* (HiGHS duals)'], B, dashed=True)
    f.box(270, 478, 200, 64, 'Price-Teacher', ['attention over the global state', 'L_dual = |lambda_s - p*|^2'], B, dashed=True)
    f.box(490, 478, 210, 64, 'distillation', ['L_distill = c_i(e) |lambda_i - sg(lambda_s)|^2', 'teacher -> student (alpha 0 -> 1)'],
          B, dashed=True)
    f.box(720, 478, 220, 64, 'COPA mixer on u~ (unchanged)', ['TD target: post-claim greedy choice', '(claim replayed on stored links)'],
          B, dashed=True)
    f.arrow([(250, 510), (268, 510)], B)
    f.arrow([(470, 510), (488, 510)], B)
    f.note(40, 566, ['Agreed content = prices (7 numbers), not an assignment. Small price errors cost little (brief, Theorem 2;',
                     'numerical check: 7 / 60 synthetic instances below the bound with ONE claim round - see dycon_umbra1/NOTES.md).',
                     'Design: docs/UMBRA_IMPLEMENTATION.md. Main arm (V0) only; U0 gate and V1-V5 deferred.'], B)
    return f


def v42():
    """DyCon v4.2 (user, 2026-12-16): one step of agent i, with a side table: learned vs hard-coded, where consensus acts."""
    f = Fig('DyCon v4.2 - one decision step of agent i (v4 jobs and map; claims fused by maximum certainty, 3 fixed rounds)',
            O, w=1480, h=660)
    common_front(f, ('MHA over own view, teammates,', 'landmarks (v4 encoder)'))
    f.frame(195, 40, 765, 330, 'radio: 3 FIXED consensus rounds per step (links, drops, delay 0-2); map merged after every round', G)
    f.box(215, 64, 175, 72, 'round 0: proposals', ['own claim: pi_self(e_i, h_i^(t-1))', 'teammates: pi_pred(.) predictions',
                                                  'allowed jobs only (mask)', 'claim = (job, p, claimant, age)'], O)
    f.box(410, 64, 165, 72, 'message of agent i', ['(id, c_i, psi_i = v4 psi + priority,', 'claim per known agent (3 each),',
                                                   'alive) = 67 numbers', '+ pi*_i (5) in the last round'], G)
    f.box(595, 64, 170, 72, 'round 1: MAX FUSION', ['per agent j keep the claim with', 'the largest p * 0.9^age', 'ties -> higher priority',
                                                    'own entry too (no averaging)'], G, solid=True)
    f.box(785, 64, 160, 72, 'map merge', ['freshest entry wins per slot', '(after every round;', 'relay = store-and-forward)'], V)
    f.box(215, 168, 260, 72, 'round 2: RESPOND, then fuse', ['l_ii <- pi_self + Delta_self(e_i, h, t, tau_t,',
                                                             'ctx_i(t), held own claim)', 'attends over the teammates\' claims;',
                                                             're-issued only if it says something new'], G)
    f.box(495, 168, 270, 72, 'round 3: ANNOUNCE', ['own job frozen and sent;', 'every neighbour ends the step knowing',
                                                    'what each agent will do'], G)
    f.box(785, 168, 160, 72, 'claim table', ['one row per agent:', 'job, certainty p,', 'claimant, age'], G)
    f.arrow([(390, 100), (408, 100)], G)
    f.arrow([(575, 100), (593, 100)], G)
    f.arrow([(680, 136), (680, 152), (345, 152), (345, 166)], G)
    f.arrow([(475, 204), (493, 204)], G)
    f.arrow([(765, 204), (783, 204)], G)
    f.arrow([(170, 158), (213, 100)])
    f.arrow([(170, 247), (200, 247), (200, 300), (213, 300)], V)
    f.box(215, 262, 730, 92, 'decode_targets (v4, hand-coded, deterministic) on the CLAIM TABLE, for every candidate own job t',
          ['harvest t: agents claimed on t matched to the present resources of colour t by greedy NEAREST PAIRS; carrying -> home',
           'intercept: invader 1 step ahead;   scout: evenly spaced points on the guard ring',
           'tau_t = [target - p_i, |.|, known, age];  a teammate\'s target is decoded by i from its own map',
           'ctx_i(t) = attention over the teammates\' claims (job, p, decoded target, map entry, priority, held item)'],
          O, solid=True)
    f.arrow([(865, 240), (865, 260)], G)
    f.box(20, 400, 150, 60, 'GRU memory', ['h_i = GRU([e_i; a_prev; ..])', 'carried all episode'], O)
    f.box(215, 400, 330, 60, 'Q-head', ['Q_i(a) = MLP([h_i; onehot(a_i); tau_i; ctx_i(a_i)])',
                                        'a_i = own claim after the rounds; 5 forces'], O, solid=True)
    f.box(575, 400, 370, 60, 'action', ['force in {none, -x, +x, -y, +y}, epsilon-greedy',
                                        'exploration: a sampled ALLOWED job, claimed with p = 1'], K)
    enc_to_gru(f, 400)
    f.arrow([(170, 430), (213, 430)])
    f.arrow([(580, 354), (580, 380), (380, 380), (380, 398)], O, 'tau_i, ctx_i, a_i', 390, 392)
    f.arrow([(545, 430), (573, 430)])
    f.frame(20, 488, 940, 162, 'TRAINING ONLY (centralised, in the simulator)', B)
    f.box(40, 516, 200, 64, 'replay windows', ['float16, 19.5 KB per window', '(v4: 36 KB); carried state', 're-run with gradients'],
          B, dashed=True)
    f.box(265, 516, 200, 64, 'COPA A-QMIX mixer', ['Q_tot = f_state(Q_1 .. Q_n)', 'monotone; TD target network'], B, dashed=True)
    f.box(490, 516, 450, 64, 'losses', ['L = L_TD + 0.1 L_job + 0.1 L_pred + 0.1 L_int',
                                        'L_job: CE(own claim, pi* = softmax_t(max_a Q([h; t; tau_t; ctx]) / beta))',
                                        'L_pred: predictions of teammates vs their claims;  v4 plan losses off'], B, dashed=True)
    f.arrow([(240, 548), (263, 548)], B)
    f.arrow([(465, 548), (488, 548)], B)
    f.note(40, 606, ['S5 (radius 0.1 L, 12 seeds): 144.6 vs v4 134.1, paired +10.6 (p = 0.023); trimmed 147.9 vs 138.3 (p = 0.049).',
                     'Radius 0.2 L (6 seeds): 155.8 vs v4 155.3 (p = 0.85): the gain needs the messages (small view).',
                     'Green = where consensus acts (rounds 1-3 and the claim table); solid boxes = the core of the step.'], B)
    # ---- side table: learned vs hard-coded, consensus
    x0, y0 = 985, 44
    rows = [('encoder (MHA)', 'learned', ''),
            ('map: observe, invader 1 step ahead', 'hard-coded', ''),
            ('map merge (freshest wins)', 'hard-coded', 'info sharing'),
            ('job availability mask', 'hard-coded', ''),
            ('own proposal pi_self', 'learned', 'input'),
            ('teammate predictions pi_pred', 'learned', 'input'),
            ('certainty p = softmax prob (T = 1)', 'fixed rule', 'input'),
            ('round 1: max fusion p * 0.9^age', 'hard-coded', 'YES'),
            ('round 2: response Delta_self', 'learned', 'YES'),
            ('round 3: announce (job frozen)', 'hard-coded', 'YES'),
            ('3 fixed rounds, message format', 'hard-coded', 'YES'),
            ('decode_targets (matching, ring)', 'hard-coded', 'uses result'),
            ('ctx_i: attention over claims', 'learned', 'uses result'),
            ('GRU memory', 'learned', ''),
            ('Q-head', 'learned', ''),
            ('job exploration', 'hard-coded', ''),
            ('A-QMIX mixer (training)', 'learned', ''),
            ('pi* target (softmax V / beta)', 'from learned Q', '')]
    f.parts.append('<rect x="%g" y="%g" width="480" height="%g" rx="8" fill="#fafafa" stroke="#bdbdbd"/>'
                   % (x0 - 10, y0 - 4, 44 + 26 * len(rows)))
    f.note(x0, y0 + 14, ['Part', ], '#1f1f1f', 10, True)
    f.note(x0 + 245, y0 + 14, ['Learned?'], '#1f1f1f', 10, True)
    f.note(x0 + 350, y0 + 14, ['Consensus?'], '#1f1f1f', 10, True)
    for k, (part, kind, cons) in enumerate(rows):
        y = y0 + 40 + 26 * k
        if k % 2 == 0:
            f.parts.append('<rect x="%g" y="%g" width="470" height="26" fill="#f0f0f0"/>' % (x0 - 6, y - 16))
        col = {'learned': O, 'from learned Q': O}.get(kind, '#555555')
        f.note(x0, y, [part], '#1f1f1f', 9.5)
        f.parts.append('<rect x="%g" y="%g" width="96" height="18" rx="4" fill="%s"/>'
                       % (x0 + 240, y - 12, FILL[O] if col == O else '#e6e6e6'))
        f.note(x0 + 246, y, [kind], col, 9.2, True)
        if cons:
            strong = cons == 'YES'
            f.parts.append('<rect x="%g" y="%g" width="96" height="18" rx="4" fill="%s" stroke="%s"/>'
                           % (x0 + 345, y - 12, G if strong else FILL[G], G))
            f.note(x0 + 351, y, [cons], '#fff' if strong else G, 9.2, True)
    f.note(x0, y0 + 60 + 26 * len(rows), ['Consensus: YES = where agents agree on who does which job',
                                          '(exact per agent within 3 hops: the most certain claim wins).',
                                          'input = what enters the rounds; uses result = reads the agreed table.',
                                          'v4 differs: averaged N x 5 logit copies (approximate agreement),',
                                          'no response round, critic sees no teammate intentions.'], '#4a4a4a', 9)
    return f


def render(name, fig, out):
    svg = fig.svg()
    (out / ('workflow_%s.svg' % name)).write_text(svg)
    page = out / ('workflow_%s.html' % name)
    page.write_text('<html><body style="margin:0;background:#fff">%s</body></html>' % svg)
    chrome = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
    if chrome is None:
        print('no Chrome: wrote %s only' % page)
        return
    png = out / ('workflow_%s.png' % name)
    subprocess.run([chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=2',
                    '--window-size=%d,%d' % (fig.w, fig.h), '--screenshot=%s' % png, page.resolve().as_uri()],
                   check=True, capture_output=True)
    print(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--only', nargs='+', help='only these figures (dycon4 dycon5 mag1 umbra1 dycon42)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (('dycon4', v4), ('dycon5', v5), ('mag1', mag1), ('umbra1', umbra1), ('dycon42', v42)):
        if not a.only or name in a.only:
            render(name, fn(), a.out)


if __name__ == '__main__':
    main()
