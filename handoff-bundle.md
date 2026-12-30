# Repository Contents

**Files:** 12 | **Characters:** 102793 | **Lines:** 2666

## Directory Structure

````
pack-src/
├── basismixer/
│   ├── assets/
│   │   └── sample_models/
│   │       └── vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/
│   │           └── config.json
│   ├── predictive_models/
│   │   ├── architectures.py
│   │   └── base.py
│   ├── utils/
│   │   ├── generic.py
│   │   ├── music.py
│   │   └── rendering.py
│   ├── __init__.py
│   └── performance_codec.py
├── bin/
│   └── render_performance.py
├── tmp/
│   └── rust-migration-analysis.md
├── README.md
└── requirements.txt
````

## Files

### basismixer/__init__.py

````py
1  | #!/usr/bin/env python
2  | """
3  | The top level of the package contains functions to extract score information
4  | with basis functions and create performance codecs
5  | """
6  | 
7  | import pkg_resources
8  | 
9  | from basismixer.performance_codec import (
10 |     PerformanceCodec,
11 |     OnsetwiseDecompositionDynamicsCodec,
12 |     TimeCodec,
13 | )
14 | from basismixer.data import make_datasets
15 | 
16 | # define a version variable
17 | __version__ = pkg_resources.get_distribution("basismixer").version
18 | 
19 | # An example basis configuration for didactic purposes
20 | BASIS_CONFIG_EXAMPLE = pkg_resources.resource_filename("basismixer", 'assets/basis_config_example.json')
21 | 
22 | MODEL_CONFIG_EXAMPLE = pkg_resources.resource_filename("basismixer", 'assets/model_config_example.json')
23 | 
24 | # A small trained model for didactic purposes
25 | TRAINED_MODEL_CONFIG_EXAMPLE = pkg_resources.resource_filename("basismixer", 'assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/config.json')
26 | TRAINED_MODEL_PARAMS_EXAMPLE = pkg_resources.resource_filename("basismixer", 'assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/model_params.pth')
27 | 
28 | TOY_MODEL_CONFIG = [[TRAINED_MODEL_CONFIG_EXAMPLE,
29 |                      TRAINED_MODEL_PARAMS_EXAMPLE]]
30 | 
````

### basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/config.json

````json
1  | {
2  |   "constructor": [
3  |     "basismixer.predictive_models",
4  |     "RecurrentModel"
5  |   ],
6  |   "args": {
7  |     "recurrent_size": 128,
8  |     "n_layers": 1,
9  |     "hidden_size": 64,
10 |     "input_names": [
11 |       "polynomial_pitch_basis.pitch",
12 |       "polynomial_pitch_basis.pitch^2",
13 |       "polynomial_pitch_basis.pitch^3",
14 |       "loudness_direction_basis.mf",
15 |       "loudness_direction_basis.loudness_incr",
16 |       "loudness_direction_basis.loudness_decr",
17 |       "loudness_direction_basis.pp",
18 |       "loudness_direction_basis.p",
19 |       "loudness_direction_basis.f",
20 |       "loudness_direction_basis.sf",
21 |       "loudness_direction_basis.ff",
22 |       "tempo_direction_basis.andante",
23 |       "tempo_direction_basis.andantino",
24 |       "tempo_direction_basis.lento",
25 |       "tempo_direction_basis.tempo_decr",
26 |       "articulation_basis.accent",
27 |       "articulation_basis.staccato",
28 |       "duration_basis.duration",
29 |       "slur_basis.slur_incr",
30 |       "slur_basis.slur_decr",
31 |       "fermata_basis.fermata",
32 |       "grace_basis.grace_note",
33 |       "grace_basis.n_grace",
34 |       "grace_basis.grace_pos",
35 |       "metrical_basis.metrical_3_4_0",
36 |       "metrical_basis.metrical_3_4_1",
37 |       "metrical_basis.metrical_3_4_weak",
38 |       "metrical_basis.metrical_3_4_2",
39 |       "metrical_basis.metrical_6_8_0",
40 |       "metrical_basis.metrical_6_8_weak",
41 |       "metrical_basis.metrical_6_8_2",
42 |       "metrical_basis.metrical_6_8_3",
43 |       "metrical_basis.metrical_6_8_5",
44 |       "metrical_basis.metrical_6_8_1",
45 |       "metrical_basis.metrical_6_8_4",
46 |       "metrical_basis.metrical_2_4_0",
47 |       "metrical_basis.metrical_2_4_weak",
48 |       "metrical_basis.metrical_2_4_1"
49 |     ],
50 |     "input_size": 38,
51 |     "output_names": [
52 |       "velocity_trend",
53 |       "beat_period_standardized"
54 |     ],
55 |     "output_size": 2,
56 |     "input_type": "onsetwise"
57 |   }
58 | }
````

### basismixer/performance_codec.py

````py
1   | #!/usr/bin/env python
2   | # -*- coding: utf-8 -*-
3   | """
4   | Performance Codec
5   | """
6   | import itertools
7   | import os
8   | import sys
9   | import numpy as np
10  | import logging
11  | 
12  | import numpy.lib.recfunctions as rfn
13  | 
14  | from scipy.interpolate import interp1d
15  | from scipy.misc import derivative
16  | 
17  | from partitura.performance import PerformedPart
18  | 
19  | from basismixer.utils import clip, get_unique_onset_idxs
20  | 
21  | LOGGER = logging.getLogger(__name__)
22  | 
23  | 
24  | class PerformanceCodec(object):
25  |     """
26  |     A Codec for decomposing a performance into expressive parameters
27  |     """
28  | 
29  |     def __init__(self, time_codec, dynamics_codec,
30  |                  default_values={}):
31  |         super().__init__()
32  |         self.time_codec = time_codec
33  | 
34  |         self.dynamics_codec = dynamics_codec
35  | 
36  |         self.parameter_names = (self.dynamics_codec.parameter_names
37  |                                 + self.time_codec.parameter_names)
38  |         self.default_values = default_values
39  | 
40  |     def encode(self, part, ppart, alignment, return_u_onset_idx=False):
41  |         """
42  |         Encode expressive parameters from a matched performance
43  | 
44  |         Parameters
45  |         ----------
46  |         matched_score : structured array
47  |             Performance matched to its score.
48  |         snote_ids : list
49  |             NoteID's of the matched notes in the performance.
50  |         return_u_onset_idx : bool
51  |             Return the indices of the unique score onsets
52  |         """
53  | 
54  |         m_score, snote_ids = to_matched_score(part, ppart, alignment)
55  | 
56  |         # Get time-related parameters
57  |         (time_params,
58  |          unique_onset_idxs) = self.time_codec.encode(
59  |             score_onsets=m_score['onset'],
60  |             performed_onsets=m_score['p_onset'],
61  |             score_durations=m_score['duration'],
62  |             performed_durations=m_score['p_duration'],
63  |             return_u_onset_idx=True)
64  | 
65  |         # Get dynamics-related parameters
66  |         dynamics_params = self.dynamics_codec.encode(
67  |             pitches=m_score['pitch'],
68  |             velocities=m_score['velocity'],
69  |             score_onsets=m_score['onset'],
70  |             score_durations=m_score['duration'],
71  |             unique_onset_idxs=unique_onset_idxs)
72  | 
73  |         # Concatenate parameters into a single matrix
74  |         parameters = rfn.merge_arrays([time_params, dynamics_params],
75  |                                       flatten=True, usemask=False)
76  | 
77  |         if return_u_onset_idx:
78  |             return parameters, snote_ids, unique_onset_idxs
79  |         else:
80  |             return parameters, snote_ids
81  | 
82  |     def decode(self, part, parameters,
83  |                snote_ids=None,
84  |                sanitize=True, part_id=None,
85  |                part_name=None,
86  |                return_alignment=False,
87  |                *args, **kwargs):
88  | 
89  |         snotes = part.notes_tied
90  | 
91  |         if snote_ids is None:
92  |             snote_ids = [n.id for n in snotes]
93  | 
94  |         # sort
95  |         snote_dict = dict((n.id, n) for n in snotes)
96  |         snote_info = np.array([(snote_dict[i].midi_pitch, snote_dict[i].start.t,
97  |                                 snote_dict[i].start.t + snote_dict[i].duration_tied)
98  |                                for i in snote_ids],
99  |                               dtype=[('pitch', 'i4'), ('onset', 'f4'), ('offset', 'f4')])
100 |         sort_idx = np.lexsort((snote_info['pitch'], snote_info['onset']))
101 | 
102 | 
103 |         bm = part.beat_map
104 |         onsets = bm(snote_info['onset'])[sort_idx]
105 |         durations = (bm(snote_info['offset']) - bm(snote_info['onset']))[sort_idx]
106 |         pitches = snote_info['pitch'][sort_idx]
107 | 
108 |         clip(pitches, 1, 127)
109 |         
110 |         # Pre-processing
111 |         if 'beat_period_mean' in parameters.dtype.names:
112 |             parameters['beat_period_mean'] = np.ones(len(parameters)) * parameters['beat_period_mean'].mean()
113 |         if 'beat_period_std' in parameters.dtype.names:
114 |             parameters['beat_period_std'] = np.ones(len(parameters)) * parameters['beat_period_std'].mean()
115 | 
116 |         dynamics_params = parameters[list(self.dynamics_codec.parameter_names)][sort_idx]
117 |         time_params = parameters[list(self.time_codec.parameter_names)][sort_idx]
118 | 
119 |         onsets_durations = self.time_codec.decode(
120 |             score_onsets=onsets,
121 |             score_durations=durations,
122 |             parameters=time_params, *args, **kwargs)
123 | 
124 |         velocities = self.dynamics_codec.decode(
125 |             pitches=pitches,
126 |             score_onsets=onsets,
127 |             score_durations=durations,
128 |             parameters=dynamics_params)
129 | 
130 |         clip(velocities, 1, 127)
131 | 
132 |         notes = []
133 |         for nid, (onset, duration), velocity, pitch in zip(snote_ids, onsets_durations, velocities, pitches):
134 |             notes.append(dict(id=nid,
135 |                               midi_pitch=int(pitch),
136 |                               note_on=onset,
137 |                               note_off=onset + duration,
138 |                               sound_off=onset + duration,
139 |                               velocity=int(velocity)))
140 |         # * rescale according to default values?
141 |         ppart = PerformedPart(id=part_id,
142 |                               part_name=part_name,
143 |                               notes=notes)
144 | 
145 |         if return_alignment:
146 |             alignment = []
147 |             for snote, pnote in zip(part.notes_tied, ppart.notes):
148 |                 alignment.append(dict(label='match',
149 |                                       score_id=snote.id,
150 |                                       performance_id=pnote['id']))
151 | 
152 |             return ppart, alignment
153 |         else:
154 | 
155 |             return ppart
156 | 
157 | 
158 | #### Methods for Time-related parameters ####
159 | 
160 | 
161 | def encode_articulation(score_durations, performed_durations,
162 |                         unique_onset_idxs, beat_period):
163 |     """
164 |     Encode articulation
165 |     """
166 |     articulation = np.zeros_like(score_durations)
167 |     for idx, bp in zip(unique_onset_idxs, beat_period):
168 | 
169 |         sd = score_durations[idx]
170 |         pd = performed_durations[idx]
171 | 
172 |         # indices of notes with duration 0 (grace notes)
173 |         grace_mask = sd <= 0
174 | 
175 |         # Grace notes have an articulation ratio of 1
176 |         sd[grace_mask] = 1
177 |         pd[grace_mask] = bp
178 |         # Compute log articulation ratio
179 |         articulation[idx] = np.log2(pd / (bp * sd))
180 | 
181 |     # articulation[np.where(np.isnan(articulation))] = 0
182 |     if len(np.where(np.isnan(articulation))[0]) != 0:
183 |         import pdb
184 |         pdb.set_trace()
185 | 
186 |     return articulation
187 | 
188 | 
189 | def decode_articulation(score_durations, articulation_parameter,
190 |                         beat_period):
191 |     """
192 |     Decode articulation
193 |     """
194 | 
195 |     art_ratio = (2 ** articulation_parameter)
196 |     dur = art_ratio * score_durations * beat_period
197 | 
198 |     return dur
199 | 
200 | 
201 | def tempo_by_average(score_onsets, performed_onsets,
202 |                      score_durations, performed_durations,
203 |                      unique_onset_idxs=None,
204 |                      input_onsets=None,
205 |                      return_onset_idxs=False):
206 |     """
207 |     Computes a tempo curve using the average of the onset times of all
208 |     notes belonging to the same score onset.
209 | 
210 |     Parameters
211 |     ----------
212 |     score_onsets : np.ndarray
213 |         Onset in beats of each note in the score.
214 |     performed_onsets : np.ndarray
215 |         Performed onsets in seconds of each note in the score.
216 |     score_durations : np.ndarray
217 |         Duration in beats of each note in the score.
218 |     performed_durations : np.ndarray
219 |         Performed duration in seconds of each note in the score.
220 |     unique_onset_idxs : np.ndarray or None (optional)
221 |         Indices of the notes with the same score onset. (By default is None,
222 |         and is therefore, inferred from `score_onsets`).
223 |     input_onsets : np.ndarray or None
224 |         Input onset times in beats at which the tempo curve is to be
225 |         sampled (by default is None, which means that the tempo curve
226 |         is returned for each unique score onset)
227 |     return_onset_idxs : bool
228 |         Return the indices of the unique score onsets (Default is False)
229 | 
230 |     Returns
231 |     -------
232 |     tempo_curve : np.ndarray
233 |         Tempo curve in seconds per beat (spb). If `input_onsets` was provided,
234 |         this array contains the value of the tempo in spb for each onset
235 |         in `input_onsets`. Otherwise, this array contains the value of the
236 |         tempo in spb for each unique score onset.
237 |     input_onsets : np.ndarray
238 |         The score onsets corresponding to each value of the tempo curve.
239 |     unique_onset_idxs: list
240 |         Each element of the list is an array of the indices of the score
241 |         corresponding to the elements in `tempo_curve`. Only returned if
242 |         `return_onset_idxs` is True.
243 |     """
244 |     # use float64, float32 led to problems that x == x + eps evaluated
245 |     # to True
246 |     score_onsets = np.array(score_onsets).astype(np.float64, copy=False)
247 |     performed_onsets = np.array(performed_onsets).astype(np.float64, copy=False)
248 |     score_durations = np.array(score_durations).astype(np.float64, copy=False)
249 |     performed_durations = np.array(performed_durations).astype(np.float64, copy=False)
250 | 
251 |     # Get unique onsets if no provided
252 |     if unique_onset_idxs is None:
253 |         # Get indices of the unique onsets (quantize score onsets)
254 |         unique_onset_idxs = get_unique_onset_idxs((1e4 * score_onsets).astype(int))
255 | 
256 |     # Get score information
257 |     score_info = get_unique_seq(onsets=score_onsets,
258 |                                 offsets=score_onsets + score_durations,
259 |                                 unique_onset_idxs=unique_onset_idxs,
260 |                                 return_diff=False)
261 |     # Get performance information
262 |     perf_info = get_unique_seq(onsets=performed_onsets,
263 |                                offsets=performed_onsets + performed_durations,
264 |                                unique_onset_idxs=unique_onset_idxs,
265 |                                return_diff=False)
266 | 
267 |     # unique score onsets
268 |     unique_s_onsets = score_info['u_onset']
269 |     # equivalent onsets
270 |     eq_onsets = perf_info['u_onset']
271 | 
272 |     # Monotonize times
273 |     eq_onset_mt, unique_s_onsets_mt = monotonize_times(eq_onsets,
274 |                                                        deltas=unique_s_onsets)
275 | 
276 |     # Estimate Beat Period
277 |     perf_iois = np.diff(eq_onset_mt)
278 |     s_iois = np.diff(unique_s_onsets_mt)
279 |     beat_period = perf_iois / s_iois
280 | 
281 |     tempo_fun = interp1d(unique_s_onsets_mt[:-1], beat_period, kind='zero',
282 |                          bounds_error=False,
283 |                          fill_value=(beat_period[0], beat_period[-1]))
284 | 
285 |     if input_onsets is None:
286 |         input_onsets = unique_s_onsets[:-1]
287 | 
288 |     tempo_curve = tempo_fun(input_onsets)
289 | 
290 |     if return_onset_idxs:
291 |         return tempo_curve, input_onsets, unique_onset_idxs
292 |     else:
293 |         return tempo_curve, input_onsets
294 | 
295 | 
296 | def tempo_by_derivative(score_onsets, performed_onsets,
297 |                         score_durations, performed_durations,
298 |                         unique_onset_idxs=None,
299 |                         input_onsets=None,
300 |                         return_onset_idxs=False):
301 |     """
302 |     Computes a tempo curve using the derivative of the average performed
303 |     onset times of all notes belonging to the same score onset with respect
304 |     to that score onset. This results in a curve that is smoother than the
305 |     tempo estimated using `tempo_by_average`.
306 | 
307 |     Parameters
308 |     ----------
309 |     score_onsets : np.ndarray
310 |         Onset in beats of each note in the score.
311 |     performed_onsets : np.ndarray
312 |         Performed onsets in seconds of each note in the score.
313 |     score_durations : np.ndarray
314 |         Duration in beats of each note in the score.
315 |     performed_durations : np.ndarray
316 |         Performed duration in seconds of each note in the score.
317 |     unique_onset_idxs : np.ndarray or None (optional)
318 |         Indices of the notes with the same score onset. (By default is None,
319 |         and is therefore, inferred from `score_onsets`).
320 |     input_onsets : np.ndarray or None
321 |         Input onset times in beats at which the tempo curve is to be
322 |         sampled (by default is None, which means that the tempo curve
323 |         is returned for each unique score onset)
324 |     return_onset_idxs : bool
325 |         Return the indices of the unique score onsets (Default is False)
326 | 
327 |     Returns
328 |     -------
329 |     tempo_curve : np.ndarray
330 |         Tempo curve in seconds per beat (spb). If `input_onsets` was provided,
331 |         this array contains the value of the tempo in spb for each onset
332 |         in `input_onsets`. Otherwise, this array contains the value of the
333 |         tempo in spb for each unique score onset.
334 |     input_onsets : np.ndarray
335 |         The score onsets corresponding to each value of the tempo curve.
336 |     unique_onset_idxs: list
337 |         Each element of the list is an array of the indices of the score
338 |         corresponding to the elements in `tempo_curve`. Only returned if
339 |         `return_onset_idxs` is True.
340 |     """
341 |     # use float64, float32 led to problems that x == x + eps evaluated
342 |     # to True
343 |     score_onsets = np.array(score_onsets).astype(np.float64, copy=False)
344 |     performed_onsets = np.array(performed_onsets).astype(np.float64, copy=False)
345 |     score_durations = np.array(score_durations).astype(np.float64, copy=False)
346 | 
347 |     performed_durations = np.array(performed_durations).astype(np.float64, copy=False)
348 | 
349 |     # Get unique onsets if no provided
350 |     if unique_onset_idxs is None:
351 |         # Get indices of the unique onsets (quantize score onsets)
352 |         unique_onset_idxs = get_unique_onset_idxs((1e4 * score_onsets).astype(int))
353 | 
354 |     # Get score information
355 |     score_info = get_unique_seq(onsets=score_onsets,
356 |                                 offsets=score_onsets + score_durations,
357 |                                 unique_onset_idxs=unique_onset_idxs,
358 |                                 return_diff=False)
359 |     # Get performance information
360 |     perf_info = get_unique_seq(onsets=performed_onsets,
361 |                                offsets=performed_onsets + performed_durations,
362 |                                unique_onset_idxs=unique_onset_idxs,
363 |                                return_diff=False)
364 | 
365 |     # unique score onsets
366 |     unique_s_onsets = score_info['u_onset']
367 |     # equivalent onsets
368 |     eq_onsets = perf_info['u_onset']
369 | 
370 |     # Monotonize times
371 |     eq_onset_mt, unique_s_onsets_mt = monotonize_times(eq_onsets,
372 |                                                        deltas=unique_s_onsets)
373 |     # Function that that interpolates the equivalent performed onsets
374 |     # as a function of the score onset.
375 |     onset_fun = interp1d(unique_s_onsets_mt, eq_onset_mt, kind='linear',
376 |                          fill_value='extrapolate')
377 | 
378 |     if input_onsets is None:
379 |         input_onsets = unique_s_onsets[:-1]
380 | 
381 |     tempo_curve = derivative(onset_fun, input_onsets, dx=0.5)
382 | 
383 |     output = [tempo_curve, input_onsets]
384 | 
385 |     if return_onset_idxs:
386 |         output.append(unique_onset_idxs)
387 | 
388 |     return output
389 | 
390 | 
391 | #### Temo Parameter Normalizations ####
392 | 
393 | def bp_scale(beat_period):
394 |     return [beat_period]
395 | 
396 | 
397 | def bp_rescale(tempo_params):
398 |     return tempo_params['beat_period']
399 | 
400 | 
401 | def beat_period_log_scale(beat_period):
402 |     return [np.log2(beat_period)]
403 | 
404 | 
405 | def beat_period_log_rescale(tempo_params):
406 |     return 2 ** tempo_params['beat_period_log']
407 | 
408 | 
409 | def beat_period_standardized_scale(beat_period):
410 |     beat_period_std = np.std(beat_period) * np.ones_like(beat_period)
411 |     beat_period_mean = np.mean(beat_period) * np.ones_like(beat_period)
412 |     beat_period_standardized = (beat_period - beat_period_mean) / beat_period_std
413 |     return [beat_period_standardized, beat_period_mean, beat_period_std]
414 | 
415 | 
416 | def beat_period_standardized_rescale(tempo_params):
417 |     return (tempo_params['beat_period_standardized'] * tempo_params['beat_period_std']
418 |             + tempo_params['beat_period_mean'])
419 | 
420 | 
421 | def beat_period_ratio_scale(beat_period):
422 |     beat_period_mean = np.mean(beat_period) * np.ones_like(beat_period)
423 |     beat_period_ratio = beat_period / beat_period_mean
424 |     return [beat_period_ratio, beat_period_mean]
425 | 
426 | 
427 | def beat_period_ratio_rescale(tempo_params):
428 |     return tempo_params['beat_period_ratio'] * tempo_params['beat_period_mean']
429 | 
430 | 
431 | def beat_period_ratio_log_scale(beat_period):
432 |     beat_period_ratio, beat_period_mean = beat_period_ratio_scale(beat_period)
433 |     return [np.log2(beat_period_ratio), beat_period_mean]
434 | 
435 | 
436 | def beat_period_ratio_log_rescale(tempo_params):
437 |     return (2 ** tempo_params['beat_period_ratio_log'] * tempo_params['beat_period_mean'])
438 | 
439 | 
440 | TEMPO_NORMALIZATION = dict(
441 |     beat_period=dict(scale=bp_scale,
442 |                      rescale=bp_rescale,
443 |                      param_names=('beat_period',)),
444 |     beat_period_log=dict(scale=beat_period_log_scale,
445 |                          rescale=beat_period_log_rescale,
446 |                          param_names=('beat_period_log',)),
447 |     beat_period_ratio=dict(scale=beat_period_ratio_scale,
448 |                            rescale=beat_period_ratio_rescale,
449 |                            param_names=('beat_period_ratio',
450 |                                         'beat_period_mean')),
451 |     beat_period_ratio_log=dict(scale=beat_period_ratio_log_scale,
452 |                                rescale=beat_period_ratio_log_rescale,
453 |                                param_names=('beat_period_ratio_log',
454 |                                             'beat_period_mean')),
455 |     beat_period_standardized=dict(scale=beat_period_standardized_scale,
456 |                                   rescale=beat_period_standardized_rescale,
457 |                                   param_names=('beat_period_standardized',
458 |                                                'beat_period_mean', 'beat_period_std'))
459 | )
460 | 
461 | #### Codecs for Dynamics ####
462 | 
463 | 
464 | class NotewiseDynamicsCodec(object):
465 |     """
466 |     Performance Codec for encoding and decoding dynamics related
467 |     expressive dymensions
468 |     """
469 |     parameter_names = ('velocity', )
470 | 
471 |     def encode(self, pitches, velocities, *args, **kwargs):
472 |         return np.array(velocities / 127.0, dtype=[('velocity', 'f4')])
473 |         # return (velocities / 127.0).reshape(-1, 1)
474 | 
475 |     def decode(self, pitches, parameters, *args, **kwargs):
476 | 
477 |         velocity = parameters['velocity']
478 | 
479 |         return np.round(velocity * 127.0)
480 | 
481 | 
482 | class OnsetwiseDecompositionDynamicsCodec(object):
483 |     """
484 |     Performance Codec for encoding and decoding dynamics related
485 |     expressive dimensions
486 |     """
487 |     parameter_names = ('velocity_trend', 'velocity_dev')
488 | 
489 |     def encode(self, pitches, velocities, score_onsets,
490 |                score_durations, unique_onset_idxs=None,
491 |                return_u_onset_idx=False,
492 |                *args, **kwargs):
493 | 
494 |         if unique_onset_idxs is None:
495 |             unique_onset_idxs = get_unique_onset_idxs(score_onsets)
496 | 
497 |         velocity_trend = np.array([np.max(velocities[uix]) for uix in unique_onset_idxs])
498 | 
499 |         parameters = np.zeros(len(pitches), dtype=[(pn, 'f4') for pn in self.parameter_names])
500 |         for i, jj in enumerate(unique_onset_idxs):
501 |             parameters['velocity_trend'][jj] = velocity_trend[i] / 127.0
502 |             parameters['velocity_dev'][jj] = (velocity_trend[i] - velocities[jj]) / 127.0
503 | 
504 |         if return_u_onset_idx:
505 |             return parameters, unique_onset_idxs
506 |         else:
507 |             return parameters
508 | 
509 |     def decode(self, parameters, *args, **kwargs):
510 | 
511 |         score_onsets = kwargs.get('score_onsets', None)
512 |         if score_onsets is None:
513 |             velocity = parameters['velocity_trend'] - parameters['velocity_dev']
514 |         else:
515 |             unique_onset_idxs = get_unique_onset_idxs(score_onsets)
516 |             velocity = parameters['velocity_trend']
517 |             vel_dev = parameters['velocity_dev']
518 |             for uix in unique_onset_idxs:
519 |                 vd = vel_dev[uix]
520 |                 vd[vd.argmin()] = 0
521 |                 velocity[uix] -= vd
522 |         return np.round(velocity * 127.0)
523 | 
524 | #### Codecs for time-related parameters ####
525 | 
526 | 
527 | class TimeCodec(object):
528 |     """
529 |     Performance Codec for encoding and decoding time related expressive
530 |     dimensions (tempo, timing and articulation)
531 |     """
532 | 
533 |     def __init__(self,
534 |                  tempo_fun=tempo_by_average,
535 |                  normalization='beat_period'):
536 |         # Get tempo normalization
537 |         try:
538 |             self.normalization = TEMPO_NORMALIZATION[normalization]
539 |         except KeyError:
540 |             raise KeyError('Unknown normalization specification: '
541 |                            '{}'.format(normalization))
542 | 
543 |         tempo_param_name = self.normalization['param_names'][0]
544 | 
545 |         self.parameter_names = ((tempo_param_name, 'timing', 'articulation_log') +
546 |                                 self.normalization['param_names'][1:])
547 | 
548 |         self.tempo_fun = tempo_fun
549 | 
550 |     def encode(self, score_onsets, performed_onsets,
551 |                score_durations, performed_durations,
552 |                return_u_onset_idx=False):
553 |         """
554 |         Compute time-related performance parameters from a performance
555 |         """
556 | 
557 |         if score_onsets.shape != performed_onsets.shape:
558 |             raise ValueError('The performance and the score should be of '
559 |                              'the same size')
560 | 
561 |         # use float64, float32 led to problems that x == x + eps
562 |         # evaluated to True
563 |         score_onsets = score_onsets.astype(np.float64, copy=False)
564 |         performed_onsets = performed_onsets.astype(np.float64, copy=False)
565 |         score_durations = score_durations.astype(np.float64, copy=False)
566 |         performed_durations = performed_durations.astype(np.float64, copy=False)
567 |         score = np.column_stack((score_onsets, score_durations))
568 |         performance = np.column_stack((performed_onsets, performed_durations))
569 | 
570 |         # Compute beat period
571 |         beat_period, s_onsets, unique_onset_idxs = self.tempo_fun(
572 |             score_onsets=score[:, 0],
573 |             performed_onsets=performance[:, 0],
574 |             score_durations=score[:, 1],
575 |             performed_durations=performance[:, 1],
576 |             return_onset_idxs=True)
577 | 
578 |         # Compute equivalent onsets
579 |         eq_onsets = (np.cumsum(np.r_[0, beat_period[:-1] * np.diff(s_onsets)]) +
580 |                      performance[unique_onset_idxs[0], 0].mean())
581 | 
582 |         # Compute tempo parameter
583 |         tempo_params = self.normalization['scale'](beat_period)
584 | 
585 |         # Compute articulation parameter
586 |         articulation_param = encode_articulation(
587 |             score_durations=score[:, 1],
588 |             performed_durations=performance[:, 1],
589 |             unique_onset_idxs=unique_onset_idxs,
590 |             beat_period=beat_period)
591 | 
592 |         # Initialize array of parameters
593 |         parameters = np.zeros(len(score),
594 |                               dtype=[(pn, 'f4') for pn in self.parameter_names])
595 |         parameters['articulation_log'] = articulation_param
596 |         for i, jj in enumerate(unique_onset_idxs):
597 |             parameters[self.normalization['param_names'][0]][jj] = tempo_params[0][i]
598 |             # Defined as in Eq. (3.9) in Thesis (pp. 34)
599 |             parameters['timing'][jj] = eq_onsets[i] - performance[jj, 0]
600 | 
601 |             for pn, tp in zip(self.normalization['param_names'][1:], tempo_params[1:]):
602 |                 parameters[pn][jj] = tp[i]
603 | 
604 |         if return_u_onset_idx:
605 |             return parameters, unique_onset_idxs
606 |         else:
607 |             return parameters
608 | 
609 |     def decode(self, score_onsets, score_durations,
610 |                parameters, *args, **kwargs):
611 |         """
612 |         Decode a performance into onsets and durations in seconds
613 |         for each note in the score.
614 |         """
615 |         score_onsets = score_onsets.astype(np.float64, copy=False)
616 |         score_durations = score_durations.astype(np.float64, copy=False)
617 | 
618 |         score_info = get_unique_seq(onsets=score_onsets,
619 |                                     offsets=score_onsets + score_durations,
620 |                                     unique_onset_idxs=None,
621 |                                     return_diff=True)
622 |         unique_s_onsets = score_info['u_onset']
623 |         unique_onset_idxs = score_info['unique_onset_idxs']
624 |         total_dur = score_info['total_dur']
625 |         diff_u_onset_score = score_info['diff_u_onset']
626 | 
627 |         time_param = np.array(
628 |             [tuple([np.mean(parameters[pn][uix])
629 |                     for pn in self.normalization['param_names']])
630 |              for uix in unique_onset_idxs],
631 |             dtype=[(pn, 'f4') for pn in self.normalization['param_names']])
632 | 
633 |         beat_period = self.normalization['rescale'](time_param)
634 | 
635 |         ioi_perf = diff_u_onset_score * beat_period
636 | 
637 |         eq_onset = np.cumsum(np.r_[0, ioi_perf])
638 | 
639 |         performance = np.zeros((len(score_onsets), 2))
640 | 
641 |         for i, jj in enumerate(unique_onset_idxs):
642 |             # decode onset
643 |             performance[jj, 0] = eq_onset[i] - parameters['timing'][jj]
644 |             # decode duration
645 |             performance[jj, 1] = decode_articulation(
646 |                 score_durations=score_durations[jj],
647 |                 articulation_parameter=parameters['articulation_log'][jj],
648 |                 beat_period=beat_period[i])
649 | 
650 |         performance[:, 0] -= np.min(performance[:, 0])
651 | 
652 |         return performance
653 | 
654 | #### Miscellaneous utilities ####
655 | 
656 | 
657 | def get_unique_seq(onsets, offsets, unique_onset_idxs=None,
658 |                    return_diff=False):
659 |     """
660 |     Get unique onsets of a sequence of notes
661 |     """
662 |     eps = np.finfo(np.float32).eps
663 | 
664 |     first_time = np.min(onsets)
665 | 
666 |     # ensure last score time is later than last onset
667 |     last_time = max(np.max(onsets) + eps, np.max(offsets))
668 | 
669 |     total_dur = last_time - first_time
670 | 
671 |     if unique_onset_idxs is None:
672 |         # unique_onset_idxs = unique_onset_idx(score[:, 0])
673 |         unique_onset_idxs = get_unique_onset_idxs(onsets)
674 | 
675 |     u_onset = np.array([np.mean(onsets[uix]) for uix in unique_onset_idxs])
676 |     # add last offset, so we have as many IOIs as notes
677 |     u_onset = np.r_[u_onset, last_time]
678 | 
679 |     output_dict = dict(
680 |         u_onset=u_onset,
681 |         total_dur=total_dur,
682 |         unique_onset_idxs=unique_onset_idxs)
683 | 
684 |     if return_diff:
685 |         output_dict['diff_u_onset'] = np.diff(u_onset)
686 | 
687 |     return output_dict
688 | 
689 | 
690 | def _is_monotonic(s, mask, strict=True, deltas=None):
691 |     """Return True when `s[mask]` is monotonic. When `strict` is True,
692 |     check for strict monotonicity.
693 | 
694 |     Parameters
695 |     ----------
696 |     s : ndarray
697 |         a sequence of numbers
698 | 
699 |     mask : ndarray(bool)
700 |         a boolean mask to be applied to `s`
701 | 
702 |     strict : bool
703 |         when True, return a strictly monotonic sequence (default: True)
704 | 
705 |     """
706 | 
707 |     if s[mask].shape[0] < 4:
708 |         return True
709 |     else:
710 |         if strict:
711 |             return np.all(np.diff(s[mask]) / np.diff(deltas[mask]) > 0.0)
712 |         else:
713 |             return np.all(np.diff(s[mask]) / np.diff(deltas[mask]) >= 0.0)
714 | 
715 | 
716 | def monotonize_times(s, strict=True, deltas=None, return_interp_seq=False):
717 |     """Interpolate linearly over as many points in `s` as necessary to
718 |     obtain a monotonic sequence. The minimum and maximum of `s` are
719 |     prepended and appended, respectively, to ensure monotonicity at
720 |     the bounds of `s`.
721 | 
722 |     Parameters
723 |     ----------
724 |     s : ndarray
725 |         a sequence of numbers
726 |     strict : bool
727 |         when True, return a strictly monotonic sequence (default: True)
728 | 
729 |     Returns
730 |     -------
731 |     ndarray
732 |        a monotonic sequence that has been linearly interpolated using a subset of s
733 | 
734 |     """
735 |     if strict:
736 |         eps = np.finfo(np.float32).eps
737 |     else:
738 |         eps = 1e-3
739 | 
740 |     _s = np.r_[np.min(s) - eps, s, np.max(s) + eps]
741 |     if deltas is not None:
742 |         _deltas = np.r_[np.min(deltas) - eps, deltas, np.max(deltas) + eps]
743 |     else:
744 |         _deltas = None
745 |     mask = np.ones(_s.shape[0], dtype=bool)
746 |     monotonic_mask = _monotonize_times(_s, mask, strict, _deltas)[1:-1]  # is the mask always changed in place?
747 |     mask[0] = mask[-1] = False
748 |     # s_mono = interp1d(idx[mask], _s[mask])(idx[1:-1])
749 |     if return_interp_seq:
750 |         idx = np.arange(_s.shape[0])
751 |         s_mono = interp1d(idx[mask], _s[mask])(idx[1:-1])
752 |         return s_mono
753 |     else:
754 |         return _s[mask], _deltas[mask]
755 | 
756 | 
757 | def _select_problematic(s, mask, deltas=None):
758 |     """Return the index i of an element of s, such that removing s[i]
759 |     reduces the non-monotonicity of s[mask]. This method assumes the
760 |     first and last element of `s` are the the minimum and maximum,
761 |     respectively.
762 | 
763 |     Parameters
764 |     ----------
765 |     s : ndarray
766 |         a sequence of numbers
767 | 
768 |     mask : ndarray(bool)
769 |         a boolean mask to be applied to s
770 | 
771 |     Returns
772 |     -------
773 |     int
774 |        an index i such that removing s[i] from s reduces
775 |        non-monotonicity
776 | 
777 |     """
778 |     if deltas is not None:
779 |         diffs = np.diff(s[mask]) / np.diff(deltas[mask])
780 |     else:
781 |         diffs = np.diff(s[mask])
782 |     # ignore first and last elements
783 |     problematic = np.argmin(diffs[1:] * diffs[:-1]) + 1
784 |     return np.where(mask)[0][problematic]
785 | 
786 | 
787 | def _monotonize_times(s, mask, strict, deltas=None):
788 |     """
789 |     Return a mask such that s[mask] is monotonic.
790 | 
791 |     """
792 | 
793 |     # print('is monotonic?')
794 |     if _is_monotonic(s, mask, strict, deltas):
795 |         # print('yes')
796 |         return mask
797 |     else:
798 |         # print('no')
799 |         p = _select_problematic(s, mask, deltas)
800 |         # print('select problematic', p)
801 |         mask[p] = False
802 | 
803 |         return _monotonize_times(s, mask, strict, deltas)
804 | 
805 | 
806 | def to_matched_score(part, ppart, alignment):
807 |     # remove repetitions from aligment note ids
808 |     for a in alignment:
809 |         if a['label'] == 'match':
810 |             # FOR MAGALOFF/ZEILINGER DO SPLIT:
811 |             # a['score_id'] = str(a['score_id']).split('-')[0]
812 |             a['score_id'] = str(a['score_id'])
813 | 
814 |     part_by_id = dict((n.id, n) for n in part.notes_tied)
815 |     ppart_by_id = dict((n['id'], n) for n in ppart.notes)
816 | 
817 |     # pair matched score and performance notes
818 | 
819 |     note_pairs = [(part_by_id[a['score_id']],
820 |                    ppart_by_id[a['performance_id']])
821 |                   for a in alignment if (a['label'] == 'match' and
822 |                                          a['score_id'] in part_by_id)]
823 | 
824 |     ms = []
825 |     # sort according to onset (primary) and pitch (secondary)
826 |     pitch_onset = [(sn.midi_pitch, sn.start.t) for sn, _ in note_pairs]
827 |     sort_order = np.lexsort(list(zip(*pitch_onset)))
828 |     beat_map = part.beat_map
829 |     snote_ids = []
830 |     for i in sort_order:
831 | 
832 |         sn, n = note_pairs[i]
833 |         sn_on, sn_off = beat_map([sn.start.t, sn.start.t + sn.duration_tied])
834 |         sn_dur = sn_off - sn_on
835 |         # hack for notes with negative durations
836 |         n_dur = max(n['sound_off'] - n['note_on'], 60 / 200 * 0.25)
837 |         ms.append((sn_on, sn_dur, sn.midi_pitch, n['note_on'], n_dur, n['velocity']))
838 |         snote_ids.append(sn.id)
839 | 
840 |     fields = [('onset', 'f4'), ('duration', 'f4'), ('pitch', 'i4'),
841 |               ('p_onset', 'f4'), ('p_duration', 'f4'), ('velocity', 'i4')]
842 | 
843 |     return np.array(ms, dtype=fields), snote_ids
844 | 
845 | 
846 | # 
847 | def get_dynamics_codec(names):
848 |     dynamics_codec = NotewiseDynamicsCodec
849 | 
850 |     if 'velocity_trend' in names or 'velocity_dev' in names:
851 | 
852 |         if 'velocity' in names:
853 | 
854 |             raise ValueError('Invalid combination of dynamics parameters')
855 | 
856 |         dynamics_codec = OnsetwiseDecompositionDynamicsCodec
857 | 
858 |     return dynamics_codec()
859 | 
860 | 
861 | def get_timing_codec(names):
862 |     normalization = 'beat_period'
863 | 
864 |     options = [['beat_period'],
865 |                ['beat_period_log'],
866 |                ['beat_period_ratio', 'beat_period_mean'],
867 |                ['beat_period_ratio_log', 'beat_period_mean'],
868 |                ['beat_period_standardized', 'beat_period_mean', 'beat_period_std']]
869 | 
870 |     normalization = options[0][0]
871 |     conflict = False
872 | 
873 |     for i, option in enumerate(options):
874 | 
875 |         option_set = set(option)
876 | 
877 |         if option_set.intersection(names):
878 | 
879 |             others = set([o for oo in options[:i] + options[i:]
880 |                           for o in oo])
881 |             bad = others.difference(option_set)
882 | 
883 |             if bad.intersection(names):
884 |                 conflict = True
885 |             else:
886 |                 conflict = False
887 |                 normalization = option[0]
888 |                 break
889 | 
890 |     if conflict:
891 |         raise ValueError('Invalid combination of tempo parameters')
892 |     else:
893 |         return TimeCodec(normalization=normalization)
894 | 
895 | 
896 | def get_performance_codec(names):
897 |     """Given a list of parameter names, return a performance codec that includes all
898 |     parameter names in the list. If no valid performance codec can be
899 |     constructed because of mutually exclusive parameter names or because of
900 |     unknown parameter names a ValueError is raised.
901 |     
902 |     Parameters
903 |     ----------
904 |     names: list
905 |         List of parameter names
906 |     
907 |     Returns
908 |     -------
909 |     PerformanceCodec
910 |     """
911 |     
912 |     dynamics_codec = get_dynamics_codec(names)
913 |     time_codec = get_timing_codec(names)
914 |     pc = PerformanceCodec(time_codec, dynamics_codec)
915 |     unknown_names = set(names).difference(pc.parameter_names)
916 |     if unknown_names:
917 |         raise ValueError('Invalid parameter names {}'.format(unknown_names))
918 |     else:
919 |         return pc
920 | 
921 | 
922 | 
````

### basismixer/predictive_models/architectures.py

````py
1   | 
2   | import numpy
3   | import torch
4   | from torch import nn
5   | 
6   | from basismixer.predictive_models.base import NNModel, standardize, get_nonlinearity
7   | 
8   | 
9   | class FeedForwardModel(NNModel):
10  |     """Simple Dense FFNN
11  |     """
12  | 
13  |     def __init__(self,
14  |                  input_size, output_size,
15  |                  hidden_size, dropout=0.0,
16  |                  nonlinearity=nn.ReLU(),
17  |                  input_names=None,
18  |                  output_names=None,
19  |                  input_type=None,
20  |                  dtype=torch.float32,
21  |                  device=None):
22  |         super().__init__(input_names=input_names,
23  |                          output_names=output_names,
24  |                          input_type=input_type,
25  |                          dtype=dtype,
26  |                          device=device,
27  |                          is_rnn=False)
28  | 
29  |         self.input_size = input_size
30  |         if not isinstance(hidden_size, (list, tuple)):
31  |             hidden_size = [hidden_size]
32  |         self.hidden_size = hidden_size
33  |         self.output_size = output_size
34  | 
35  |         if not isinstance(dropout, (list, tuple)):
36  |             self.dropout = len(self.hidden_size) * [dropout]
37  |         else:
38  |             if len(dropout) != len(self.hidden_size):
39  |                 raise ValueError('`dropout` should be the same length '
40  |                                  'as `hidden_size`.')
41  | 
42  |         if not isinstance(nonlinearity, (list, tuple)):
43  |             self.nonlinearity = len(self.hidden_size) * [nonlinearity]
44  |         else:
45  |             if len(nonlinearity) != len(self.hidden_size):
46  |                 raise ValueError('`nonlinearity` should be the same length ',
47  |                                  'as `hidden_size`.')
48  | 
49  |         self.nonlinearity = [get_nonlinearity(nl) for nl in self.nonlinearity]
50  | 
51  |         if self.output_names is None:
52  |             self.output_names = [str(i) for i in range(self.output_size)]
53  | 
54  |         in_features = input_size
55  |         hidden_layers = []
56  |         for hs, p, nl in zip(self.hidden_size, self.dropout, self.nonlinearity):
57  |             hidden_layers.append(nn.Linear(in_features, hs))
58  |             in_features = hs
59  |             hidden_layers.append(nl)
60  | 
61  |             if p != 0:
62  |                 hidden_layers.append(nn.Dropout(p))
63  | 
64  |         self.hidden_layers = nn.Sequential(*hidden_layers)
65  | 
66  |         self.output = nn.Linear(in_features=self.hidden_size[-1],
67  |                                 out_features=self.output_size)
68  | 
69  |     @standardize
70  |     def forward(self, x):
71  |         h = self.hidden_layers(x)
72  |         output = self.output(h)
73  |         return output
74  | 
75  | 
76  | class RecurrentModel(NNModel):
77  |     """Simple RNN
78  |     """
79  | 
80  |     def __init__(self,
81  |                  input_size, output_size,
82  |                  recurrent_size, hidden_size,
83  |                  n_layers=1, dropout=0.0,
84  |                  recurrent_unit='GRU',
85  |                  dense_nl=nn.ReLU(),
86  |                  bidirectional=True,
87  |                  batch_first=True,
88  |                  input_names=None,
89  |                  output_names=None,
90  |                  input_type=None,
91  |                  dtype=torch.float32,
92  |                  device=None):
93  |         super().__init__(input_names=input_names,
94  |                          output_names=output_names,
95  |                          input_type=input_type,
96  |                          dtype=dtype,
97  |                          device=device,
98  |                          is_rnn=True)
99  |         self.input_size = input_size
100 |         self.recurrent_size = recurrent_size
101 |         self.hidden_size = hidden_size
102 |         self.output_size = output_size
103 |         self.n_layers = n_layers
104 |         self.batch_first = batch_first
105 |         self.bidirectional = bidirectional
106 |         self.recurrent_unit = recurrent_unit
107 |         if recurrent_unit == 'GRU':
108 |             recurrent_unit = nn.GRU
109 |         elif recurrent_unit == 'LSTM':
110 |             recurrent_unit = nn.LSTM
111 |         else:
112 |             raise Exception(recurrent_unit + "is not supported as recurrent unit")
113 | 
114 |         self.rnn = recurrent_unit(input_size, self.recurrent_size,
115 |                           self.n_layers,
116 |                           batch_first=batch_first, dropout=dropout,
117 |                           bidirectional=self.bidirectional)
118 |         dense_in_features = (self.recurrent_size * 2 if
119 |                              self.bidirectional else self.recurrent_size)
120 |         self.dense = nn.Linear(in_features=dense_in_features,
121 |                                out_features=self.hidden_size)
122 |         self.dense_nl = get_nonlinearity(dense_nl)
123 |         self.output = nn.Linear(in_features=self.hidden_size,
124 |                                 out_features=output_size)
125 | 
126 |         if self.output_names is None:
127 |             self.output_names = [str(i) for i in range(self.output_size)]
128 | 
129 |     def init_hidden(self, x):
130 |         if self.bidirectional:
131 |             n_layers = 2 * self.n_layers
132 |         else:
133 |             n_layers = self.n_layers
134 |         if self.recurrent_unit == 'LSTM':
135 |             return (torch.zeros(n_layers, x.size(0), self.recurrent_size).type(x.type()),
136 |                     torch.zeros(n_layers, x.size(0), self.recurrent_size).type(x.type()))
137 |         return torch.zeros(n_layers, x.size(0), self.recurrent_size).type(x.type())
138 | 
139 |     @standardize
140 |     def forward(self, x):
141 |         batch_size = x.size(0)
142 |         seq_len = x.size(1)
143 |         h0 = self.init_hidden(x)
144 |         # tensor of shape (batch_size, seq_len, hidden_size*2) if bidirectional, tuple of 2 tensors if LSTM
145 |         output, h = self.rnn(x, h0)
146 |         flatten_shape = (self.recurrent_size * 2
147 |                          if self.bidirectional else self.recurrent_size)
148 |         dense = self.dense_nl(self.dense(output.contiguous().view(-1, flatten_shape)))
149 |         y = self.output(dense)
150 |         y = y.view(batch_size, seq_len, self.output_size)
151 | 
152 |         return y
153 | 
````

### basismixer/predictive_models/base.py

````py
1   | import importlib
2   | from abc import ABC, abstractmethod
3   | from collections import defaultdict
4   | 
5   | import numpy as np
6   | import torch
7   | from torch import nn
8   | 
9   | from basismixer.utils import (
10  |     notewise_to_onsetwise,
11  |     onsetwise_to_notewise,
12  |     get_unique_onset_idxs,
13  | )
14  | 
15  | 
16  | def get_object_from_location(location, name):
17  |     module = importlib.import_module(location)
18  |     return getattr(module, name)
19  | 
20  | 
21  | def get_nonlinearity(nonlinearity):
22  | 
23  |     error = ValueError(
24  |         "The nonlinearity has to be a string, a tuple with the first element being "
25  |         "a string and the second a dictionary specifying the keyworkd arguments "
26  |         "for building a nonlinearity or a callable"
27  |     )
28  |     if nonlinearity is None:
29  |         nonlinearity = nn.Identity()
30  |     elif isinstance(nonlinearity, str):
31  |         try:
32  |             nonlinearity = getattr(nn, nonlinearity)()
33  |         except:
34  |             raise ValueError("Nonlinearity not found")
35  |     elif isinstance(nonlinearity, (list, tuple)):
36  |         if not isinstance(nonlinearity[0], str):
37  |             raise ValueError(
38  |                 "If the given nonlinearity is a tuple, the first entry needs to be a string"
39  |             )
40  |         nonlinearity = getattr(nn, nonlinearity[0])(**nonlinearity[1])
41  | 
42  |     elif not callable(nonlinearity):
43  |         raise error
44  | 
45  |     return nonlinearity
46  | 
47  | 
48  | def set_params(m, params):
49  |     m.load_state_dict(params)
50  | 
51  | 
52  | def construct_model(arch_spec, params=None):
53  |     constructor = get_object_from_location(*arch_spec["constructor"])
54  |     m = constructor(**arch_spec["args"])
55  | 
56  |     if params:
57  |         set_params(m, params)
58  | 
59  |     m.type(torch.float32)
60  | 
61  |     return m
62  | 
63  | 
64  | def standardize(func):
65  |     """Standardization decorator for forward method of NNModels."""
66  | 
67  |     def wrapper(self, x):
68  |         return (
69  |             func(self, (x - self.in_mean) / self.in_std) * self.out_std + self.out_mean
70  |         )
71  | 
72  |     return wrapper
73  | 
74  | 
75  | class FullPredictiveModel(nn.Module):
76  |     """Meta model for predicting an expressive performance"""
77  | 
78  |     def __init__(
79  |         self,
80  |         models,
81  |         input_names,
82  |         output_names,
83  |         default_values={},
84  |         overlapping_output_strategy="mean",
85  |     ):
86  |         super().__init__()
87  |         self.models = nn.ModuleList(
88  |             construct_model(m) if isinstance(m, dict) else m for m in models
89  |         )
90  |         self.input_names = np.array(input_names)
91  |         self.output_names = np.array(output_names)
92  |         self.default_values = default_values
93  |         self.overlapping_output_strategy = overlapping_output_strategy
94  | 
95  |         # check that there is a default value for each expressive parameter
96  |         if len(set(default_values.keys()).difference(set(self.output_names))) != 0:
97  |             raise KeyError(
98  |                 "`default_values` must contain a value for each "
99  |                 "parameter in `output_names`."
100 |             )
101 | 
102 |         # indices of the basis functions for each model
103 |         self.model_bf_idxs = []
104 |         for model in self.models:
105 |             bf_idxs = np.array(
106 |                 [int(np.where(self.input_names == bf)[0]) for bf in model.input_names]
107 |             )
108 |             self.model_bf_idxs.append(bf_idxs)
109 | 
110 |         # indices of the models for each parameter
111 |         self.model_param_idxs = defaultdict(list)
112 |         for pn in self.output_names:
113 |             for i, model in enumerate(self.models):
114 |                 if pn in model.output_names:
115 |                     self.model_param_idxs[pn].append(i)
116 | 
117 |     def predict(self, x, score_onsets):
118 | 
119 |         if x.ndim != 2:
120 |             raise ValueError("The inputs should be a 2D array")
121 | 
122 |         unique_onset_idxs = get_unique_onset_idxs(score_onsets)
123 | 
124 |         _predictions = []
125 | 
126 |         for bf_idxs, model in zip(self.model_bf_idxs, self.models):
127 |             # Get slice of the input corresponding to the bfs
128 |             # used in the model
129 |             model_input = x[:, bf_idxs]
130 | 
131 |             # aggregate bfs per onset
132 |             if model.input_type == "onsetwise":
133 |                 model_input = notewise_to_onsetwise(model_input, unique_onset_idxs)
134 |             # make predictions
135 |             preds = model.predict(model_input)
136 | 
137 |             # expand predictions per each note
138 |             if model.input_type == "onsetwise":
139 |                 preds = onsetwise_to_notewise(preds, unique_onset_idxs)
140 | 
141 |             _predictions.append(preds)
142 | 
143 |         # structured array for holding expressive parameters
144 |         predictions = np.zeros(
145 |             len(score_onsets), dtype=[(pn, "f4") for pn in self.output_names]
146 |         )
147 |         # assign predictions according to the overlapping strategy
148 |         # or default value
149 |         for pn in self.output_names:
150 |             model_idxs = self.model_param_idxs[pn]
151 |             if len(model_idxs) > 0:
152 |                 if self.overlapping_output_strategy == "FIFO":
153 |                     predictions[pn] = _predictions[model_idxs[0]][pn]
154 | 
155 |                 elif self.overlapping_output_strategy == "mean":
156 |                     predictions[pn] = np.mean(
157 |                         np.column_stack([_predictions[mix][pn] for mix in model_idxs]),
158 |                         axis=1,
159 |                     )
160 |             else:
161 |                 predictions[pn] = np.ones(len(score_onsets)) * self.default_values[pn]
162 |         return predictions
163 | 
164 | 
165 | class PredictiveModel(ABC):
166 |     """
167 |     Predictive Model
168 |     """
169 | 
170 |     def __init__(
171 |         self,
172 |         input_names=None,
173 |         output_names=None,
174 |         is_rnn=False,
175 |         input_type=None,
176 |         requires_onset_info=False,
177 |     ):
178 |         # name of input features
179 |         self.input_names = input_names
180 |         # name of output features
181 |         self.output_names = output_names
182 |         # if the model is
183 |         self.is_rnn = is_rnn
184 |         # if the input is onsetwise or notewise
185 |         self.input_type = input_type
186 |         # if the model requires onset information
187 |         self.requires_onset_info = requires_onset_info
188 | 
189 |         if self.requires_onset_info:
190 |             # if 'onset' not in self.input_names or 'score_position' not in self.input_names:
191 |             #     raise ValueError('This model requires onset information as input')
192 |             if "onset" in self.input_names:
193 |                 self.onset_idx = self.input_names.index("onset")
194 |             elif "score_position" in self.input_names:
195 |                 self.onset_idx = self.input_names.index("score_position")
196 |             else:
197 |                 raise ValueError("This model requires onset information as input")
198 | 
199 |     @abstractmethod
200 |     def __call__(self, *args, **kwargs):
201 |         """The predictive model is a callable itself that computes an
202 |         output (i.e., predictions of expressive parameters) given some
203 |         inputs. This method has to be implemented in each subclass
204 |         """
205 |         pass
206 | 
207 |     def predict(self, x):
208 |         """
209 |         Predict
210 |         """
211 |         # reshape for recurrent models
212 |         do_reshape = self.is_rnn and len(x.shape) < 3
213 |         if do_reshape:
214 |             x = x[np.newaxis]
215 | 
216 |         device = self.__dict__.get("device", None)
217 |         if device is None:
218 |             try:
219 |                 device = next(self.parameters()).device
220 |             except (AttributeError, StopIteration):
221 |                 device = torch.device("cpu")
222 | 
223 |         if isinstance(self, nn.Module) and isinstance(x, np.ndarray):
224 |             mx = torch.tensor(x).type(self.dtype).to(device)
225 |         else:
226 |             mx = x.type(self.dtype).to(device)
227 | 
228 |         transpose_batch = False
229 |         if hasattr(self, "batch_first"):
230 |             if not self.batch_first:
231 |                 print("transpose")
232 |                 mx = mx.transpose(0, 1)
233 |                 transpose_batch = True
234 |         # model predictions
235 |         predictions = self(mx)
236 | 
237 |         if transpose_batch:
238 |             predictions = predictions.transpose(0, 1)
239 | 
240 |         # predictions as numpy array
241 |         if isinstance(predictions, torch.Tensor):
242 |             predictions = predictions.data.detach().cpu().numpy()
243 | 
244 |         if do_reshape:
245 |             predictions = predictions[0]
246 | 
247 |         # Output as structured array
248 |         if predictions.ndim < 3:
249 |             output = np.zeros(
250 |                 len(predictions), dtype=[(pn, "f4") for pn in self.output_names]
251 |             )
252 |             for i, pn in enumerate(self.output_names):
253 |                 output[pn] = predictions[:, i]
254 |         else:
255 |             output = []
256 |             for p in predictions:
257 |                 out = np.zeros(len(p), dtype=[(pn, "f4") for pn in self.output_names])
258 |                 for i, pn in enumerate(self.output_names):
259 |                     out[pn] = p[:, i]
260 |                 output.append(out)
261 |             output = np.array(output)
262 | 
263 |         return output
264 | 
265 | 
266 | class NNModel(nn.Module, PredictiveModel):
267 |     """
268 |     Base model for Neural Network Models
269 |     """
270 | 
271 |     def __init__(
272 |         self,
273 |         input_names=None,
274 |         output_names=None,
275 |         input_type=None,
276 |         dtype=torch.float32,
277 |         device=None,
278 |         is_rnn=False,
279 |         requires_onset_info=False,
280 |     ):
281 |         nn.Module.__init__(self)
282 |         PredictiveModel.__init__(
283 |             self,
284 |             input_names=input_names,
285 |             output_names=output_names,
286 |             is_rnn=is_rnn,
287 |             input_type=input_type,
288 |             requires_onset_info=requires_onset_info,
289 |         )
290 |         self.dtype = dtype
291 |         self.to(device)
292 |         self.register_buffer("in_mean", torch.zeros(len(input_names)))
293 |         self.register_buffer("in_std", torch.ones(len(input_names)))
294 |         self.register_buffer("out_mean", torch.zeros(len(output_names)))
295 |         self.register_buffer("out_std", torch.ones(len(output_names)))
296 | 
297 |     @property
298 |     def dtype(self):
299 |         return self._dtype
300 | 
301 |     @dtype.setter
302 |     def dtype(self, dtype):
303 |         self._dtype = dtype
304 |         self.type(dtype)
305 | 
306 |     def to(self, *args, **kwargs):
307 |         result = super().to(*args, **kwargs)
308 |         try:
309 |             self.device = next(result.parameters()).device
310 |         except StopIteration:
311 |             pass  # needn't update device if we have no params
312 |         return result
313 | 
````

### basismixer/utils/generic.py

````py
1   | #!/usr/bin/env python
2   | import pickle
3   | import bz2
4   | import os
5   | import tempfile
6   | from collections import defaultdict
7   | 
8   | import numpy as np
9   | from torch.utils.data import ConcatDataset
10  | 
11  | 
12  | def load_pyc_bz(fn):
13  |     return pickle.load(bz2.BZ2File(fn, 'r'))
14  | 
15  | 
16  | def save_pyc_bz(d, fn):
17  |     pickle.dump(d, bz2.BZ2File(fn, 'w'), pickle.HIGHEST_PROTOCOL)
18  | 
19  | 
20  | def to_memmap(a, folder=None):
21  | 
22  |     if folder:
23  |         os.makedirs(folder, exist_ok=True)
24  | 
25  |     f = tempfile.NamedTemporaryFile(suffix='.npy', dir=folder)
26  |     np.save(f.name, a)
27  |     a_memmap = np.load(f.name, mmap_mode='r')
28  |     return a_memmap
29  | 
30  | 
31  | def pair_files(folder_dict, full_path=True, by_prefix=True):
32  |     """Pair files in different directories by their filenames.
33  | 
34  |     The function returns a dictionary where the keys are the matched
35  |     part of the filenames and the values are dictonaries. The keys of
36  |     each of these dictionaries coincide with the keys in
37  |     `folder_dict`. The value for a given key is a set of paired files
38  |     in the corresponding folder.
39  | 
40  |     Parameters
41  |     ----------
42  |     folder_dict : dict
43  |         Dictionary with arbitrary labels as keys and directory paths
44  |         as values.
45  |     full_path : bool, optional
46  |         When True, return the full paths of the files. Otherwise only
47  |         filenames are returned, omitting the directories.Defaults to
48  |         True.
49  |     by_prefix : bool, optional
50  |         When True two files in different directories are paired
51  |         whenever one filename (excluding the extension) is a prefix of
52  |         the other. Otherwise files are only paired when the filenames
53  |         excluding the extensions are equal. Defaults to True.
54  | 
55  |     Returns
56  |     -------
57  |     dict
58  |         A dictionary with the paired files..
59  | 
60  |     """
61  |     result = defaultdict(lambda: defaultdict(set))
62  | 
63  |     for label, directory in folder_dict.items():
64  |         for f in os.listdir(directory):
65  |             path = os.path.join(directory, f)
66  |             if os.path.isfile(path):
67  |                 name = os.path.splitext(f)[0]
68  |                 if full_path:
69  |                     result[name][label].add(path)
70  |                 else:
71  |                     result[name][label].add(f)
72  | 
73  |     if by_prefix and result:
74  | 
75  |         # sort by length
76  |         snames = sorted(result.keys(), key=lambda x: len(x))
77  |         # sort lexicographically
78  |         snames.sort()
79  |         cur = snames.pop(0)
80  |         merged = set()
81  |         while snames:
82  |             nxt = snames.pop(0)
83  |             if nxt.startswith(cur):
84  |                 for k, v in result[nxt].items():
85  |                     if k in result[cur]:
86  |                         result[cur][k].update(v)
87  |                     else:
88  |                         result[cur][k] = v
89  |                 merged.add(nxt)
90  |             else:
91  |                 cur = nxt
92  | 
93  |         for n in merged:
94  |             del result[n]
95  | 
96  |     # remove_incomplete items
97  |     labels = set(folder_dict.keys())
98  |     todo_delete = [k for k, k_labels in result.items()
99  |                    if not set(k_labels) == labels]
100 |     for k in todo_delete:
101 |         del result[k]
102 | 
103 |     return result
104 | 
105 | 
106 | def clip(v, low=0, high=127):
107 |     """Clip values in `v` to the range `[low, high]`. The array is
108 |     modified in-place.
109 | 
110 |     Parameters
111 |     ----------
112 |     v : ndarray
113 |         Array of numbers
114 |     low : number, optional
115 |         Low bound. Defaults to 0.
116 |     high : number, optional
117 |         High bound. Defaults to 127.
118 | 
119 |     """
120 |     too_low = np.where(v < low)[0]
121 | 
122 |     if len(too_low) > 0:
123 |         # LOGGER.warning('Clipping {} low values'.format(too_low))
124 |         v[too_low] = low
125 | 
126 |     too_high = np.where(v > high)[0]
127 | 
128 |     if len(too_high) > 0:
129 |         # LOGGER.warning('Clipping {} high values'.format(too_high))
130 |         v[too_high] = high
131 | 
132 | 
133 | def split_datasets_by_piece(datasets, fold=0, folds=5, dataset_name='magaloff'):
134 |     from partitura.utils import partition
135 |     from pandas_ods_reader import read_ods
136 | 
137 |     if dataset_name == 'asap':
138 |         # This does not seem to work...
139 |         ods = read_ods("../basismixer/assets/perfwise_insertions_deletions.ods")
140 | 
141 |         relevant = ods.values[:, :2]
142 |         robust = [r[0].split('asap-dataset\\')[1] for r in relevant if r[1] in ['c']]  # , 'c + highs', 'c + ornaments'
143 | 
144 |         robust_performances = []
145 |         for d in datasets:
146 |             for r in robust:
147 |                 if d.perf_name in r and d.name in r:
148 |                     robust_performances.append(d)
149 |         datasets = robust_performances
150 | 
151 |     by_piece = partition(lambda d: d.name, datasets)
152 |     pieces = list(by_piece.keys())
153 | 
154 |     RNG = np.random.RandomState(1984)
155 |     RNG.shuffle(pieces)
156 | 
157 | 
158 |     test_size = 1 / folds
159 |     n_test = max(1, int(np.round(test_size*len(pieces))))
160 |     n_train = len(pieces) - n_test
161 | 
162 |     if n_train < 1:
163 |         raise Exception('Not enough pieces to split datasets according '
164 |                         'to the specified test/validation proportions')
165 | 
166 |     test_start = n_test * fold
167 |     test_end = n_test * (1 + fold)
168 |     test_pieces = pieces[test_start:test_end]
169 |     train_pieces = [p for p in pieces if not p in test_pieces]
170 | 
171 |     test_set = [d for pd in [by_piece[p] for p in test_pieces] for d in pd]
172 |     train_set = [d for pd in [by_piece[p] for p in train_pieces] for d in pd]
173 | 
174 |     return (ConcatDataset(train_set),
175 |             ConcatDataset(test_set))
176 | 
````

### basismixer/utils/music.py

````py
1   | """
2   | Music related utilities
3   | """
4   | import numpy as np
5   | from partitura import load_musicxml, load_score_midi, load_via_musescore
6   | import torch
7   | from partitura.score import Part, Score, merge_parts
8   | 
9   | from basismixer.utils import load_pyc_bz
10  | 
11  | def _to_part(score):
12  |     """Newer partitura versions return a `Score`; merge it into a single `Part`."""
13  |     if isinstance(score, Score):
14  |         parts = list(score.parts)
15  |         return parts[0] if len(parts) == 1 else merge_parts(parts)
16  |     return score
17  | 
18  | 
19  | def load_score(score_fn):
20  |     """
21  |     Load a score format supported by partitura. Currently the accepted formats are
22  |     MusicXML and MIDI (native Python support), plus all formats for which MuseScore
23  |     has support import-support (requires MuseScore 3)
24  | 
25  |     Parameters
26  |     ----------
27  |     score_fn : str
28  |         Filename of the score to load.
29  | 
30  |     Returns
31  |     -------
32  |     :class:`partitura.score.Part`
33  |         A score part.
34  |     """
35  |     part = None
36  |     # Load MusicXML
37  |     try:
38  |         return _to_part(load_musicxml(score_fn, force_note_ids='keep'))
39  |     except:
40  |         pass
41  |     # Load MIDI
42  |     try:
43  |         return _to_part(load_score_midi(score_fn, assign_note_ids=True))
44  |     except:
45  |         pass
46  |     # Load MuseScore
47  |     try:
48  |         return _to_part(load_via_musescore(score_fn, force_note_ids='keep'))
49  |     except:
50  |         pass
51  |     # Load a part in compressed pickle format
52  |     try:
53  |         part = load_pyc_bz(score_fn)
54  |         if isinstance(part, Part):
55  |             return part
56  |         else:
57  |             part = None
58  |     except:
59  |         pass
60  |     if part is None:
61  |         raise ValueError('The score is not in one of the supported formats')
62  | 
63  | 
64  | def get_unique_onset_idxs(onsets, eps=1e-6, return_unique_onsets=False):
65  |     """
66  |     Get unique onsets and their indices.
67  | 
68  |     Parameters
69  |     ----------
70  |     onsets : np.ndarray
71  |         Score onsets in beats.
72  |     eps : float
73  |         Small epsilon (for dealing with quantization in symbolic scores).
74  |         This is particularly useful for dealing with triplets and other
75  |         similar rhytmical structures that do not have a finite decimal
76  |         representation.
77  |     return_unique_onsets : bool (optional)
78  |         If `True`, returns the unique score onsets.
79  | 
80  |     Returns
81  |     -------
82  |     unique_onset_idxs : np.ndarray
83  |         Indices of the unique onsets in the score.
84  |     unique_onsets : np.ndarray
85  |         Unique score onsets
86  |     """
87  |     # Do not assume that the onsets are sorted
88  |     # (use a stable sorting algorithm for preserving the order
89  |     # of elements with the same onset, which is useful e.g. if the
90  |     # notes within a same onset are ordered by pitch)
91  |     sort_idx = np.argsort(onsets, kind='mergesort')
92  |     split_idx = np.where(np.diff(onsets[sort_idx]) > eps)[0] + 1
93  |     unique_onset_idxs = np.split(sort_idx, split_idx)
94  | 
95  |     if return_unique_onsets:
96  |         # Instead of np.unique(onsets)
97  |         unique_onsets = np.array([onsets[uix].mean()
98  |                                   for uix in unique_onset_idxs])
99  | 
100 |         return unique_onset_idxs, unique_onsets
101 |     else:
102 |         return unique_onset_idxs
103 | 
104 | 
105 | def notewise_to_onsetwise(notewise_inputs, unique_onset_idxs):
106 |     """Agregate basis functions per onset
107 |     """
108 |     if isinstance(notewise_inputs, np.ndarray):
109 |         if notewise_inputs.ndim == 1:
110 |             shape = len(unique_onset_idxs)
111 |         else:
112 |             shape = (len(unique_onset_idxs), ) + notewise_inputs.shape[1:]
113 |         onsetwise_inputs = np.zeros(shape,
114 |                                     dtype=notewise_inputs.dtype)
115 |     elif isinstance(notewise_inputs, torch.Tensor):
116 |         onsetwise_inputs = torch.zeros((len(unique_onset_idxs),
117 |                                         notewise_inputs.shape[1]),
118 |                                        dtype=notewise_inputs.dtype)
119 | 
120 |     for i, uix in enumerate(unique_onset_idxs):
121 |         try:
122 |             onsetwise_inputs[i] = notewise_inputs[uix].mean(0)
123 |         except TypeError:
124 |             for tn in notewise_inputs.dtype.names:
125 |                 onsetwise_inputs[i][tn] = notewise_inputs[uix][tn].mean()
126 |     return onsetwise_inputs
127 | 
128 | 
129 | def onsetwise_to_notewise(onsetwise_input, unique_onset_idxs):
130 |     """Expand onsetwise predictions for each note
131 |     """
132 |     n_notes = sum([len(uix) for uix in unique_onset_idxs])
133 |     if isinstance(onsetwise_input, np.ndarray):
134 |         if onsetwise_input.ndim == 1:
135 |             shape = n_notes
136 |         else:
137 |             shape = (n_notes, ) + onsetwise_input.shape[1:]        
138 |         notewise_inputs = np.zeros(shape, dtype=onsetwise_input.dtype)
139 |     elif isinstance(onsetwise_input, torch.Tensor):
140 |         notewise_inputs = torch.zeros(n_notes, dtype=onsetwise_input.dtype)
141 |     for i, uix in enumerate(unique_onset_idxs):
142 |         notewise_inputs[uix] = onsetwise_input[[i]]
143 |     return notewise_inputs
144 | 
````

### basismixer/utils/rendering.py

````py
1   | """
2   | Utilities for rendering performances
3   | """
4   | import numpy as np
5   | 
6   | from .generic import clip
7   | 
8   | DEFAULT_BPM = 108
9   | 
10  | DEFAULT_VALUES = dict(
11  |     velocity_trend=55,
12  |     velocity_dev=0,
13  |     velocity=55,
14  |     beat_period=60/DEFAULT_BPM,
15  |     beat_period_log=np.log2(60/DEFAULT_BPM),
16  |     beat_period_ratio=1,
17  |     beat_period_ratio_log=0,
18  |     beat_period_standardized=0,
19  |     beat_period_mean=60/DEFAULT_BPM,
20  |     beat_period_std=0.1,
21  |     timing=0,
22  |     articulation_log=0
23  | )
24  | 
25  | RENDER_CONFIG = dict(
26  |     velocity_trend=dict(
27  |         # normalization=dict(type='standardize',
28  |         #                    mean=55 / 127,
29  |         #                    std=10 / 127),
30  |         normalization=None,
31  |         max=108 / 127,
32  |         min=15 / 127),
33  |     velocity_dev=dict(
34  |         # normalization=dict(type='standardize',
35  |         #                    mean=5 / 127,
36  |         #                    std=3 / 127),
37  |         normalization=None,
38  |         max=20 / 127,
39  |         min=0 / 127),
40  |     velocity=dict(
41  |         normalization=None,
42  |         max=108 / 127,
43  |         min=20 / 127),
44  |     beat_period=dict(
45  |         # normalization=dict(type='standardize',
46  |         #                    mean=60 / 72,
47  |         #                    std=0.1),
48  |         normalization=None,
49  |         max=3,
50  |         min=60 / 200),
51  |     beat_period_log=dict(
52  |         normalization=None,
53  |         max=np.log2(3),
54  |         min=np.log2(60 / 200)),
55  |     beat_period_ratio=dict(
56  |         normalization=None,
57  |         max=3,
58  |         min=1/3),
59  |     beat_period_standardized=dict(
60  |         # normalization=dict(type='standardize',
61  |         #                    mean=0,
62  |         #                    std=0.5),
63  |         normalization=None,
64  |         max=3,
65  |         min=-3),
66  |     beat_period_mean=dict(
67  |         # normalization=dict(type='constant',
68  |         #                    value=1.5),
69  |         normalization=None,
70  |         max=3,
71  |         min=60 / 200),
72  |     beat_period_std=dict(
73  |         # normalization=dict(type='minmax',
74  |         #                    highest=1,
75  |         #                    lowest=0.1),
76  |         normalization=None,
77  |         max=2.5,
78  |         min=0),
79  |     timing=dict(
80  |         # normalization=dict(type='minmax',
81  |         #                    highest=0.02,
82  |         #                    lowest=0.02),
83  |         normalization=None,
84  |         max=0.05,
85  |         min=-0.05),
86  |     articulation_log=dict(
87  |         # normalization=dict(type='standardize',
88  |         #                    mean=0,
89  |         #                    std=0.3),
90  |         normalization=None,
91  |         max=1.5,
92  |         min=-1.25)
93  | )
94  | 
95  | def sanitize_performed_part(ppart):
96  |     """Avoid negative durations in notes.
97  | 
98  |     """
99  | 
100 |     note_messages = []
101 |     for i, n in enumerate(ppart.notes):
102 | 
103 |         if n['note_off'] < n['note_on']:
104 |             n['note_off'] = n['note_on']
105 | 
106 |         if n['sound_off'] < n['note_off']:
107 |             n['sound_off'] = n['note_off']
108 | 
109 |         note_messages += [(n['note_on'], 1, i),
110 |                           (n['sound_off'], 0, i)]
111 | 
112 |     note_messages = note_messages
113 |     note_messages.sort(key=lambda x: x[0])
114 | 
115 |     active_notes = {}
116 |     eps = 1e-4
117 |     for t, mt, i in note_messages:
118 |         note = ppart.notes[i]
119 |         pitch = note['midi_pitch']
120 | 
121 |         if mt == 1:
122 |             if pitch in active_notes:
123 |                 # get previous sounding note
124 |                 prev_sounding_note = ppart.notes[active_notes[pitch]]
125 |                 # adjust sound off of the note
126 |                 prev_sounding_note['sound_off'] = t - eps
127 | 
128 |             # update current sounding note
129 |             active_notes[pitch] = i
130 | 
131 |         else:
132 |             # import pdb
133 |             # pdb.set_trace()
134 |             if pitch in active_notes:
135 |                 # If note off, remove note from active notes
136 |                 del active_notes[pitch]
137 | 
138 | 
139 | def post_process_predictions(predictions, render_config=RENDER_CONFIG):
140 | 
141 |     for pn in predictions.dtype.names:
142 |         config = render_config.get(pn, RENDER_CONFIG[pn])
143 |         predictions[pn] = normalize_predictions(predictions[pn], config['normalization'])
144 |         clip(predictions[pn], low=config['min'], high=config['max'])
145 |         print(pn, predictions[pn].min(), predictions[pn].mean(), predictions[pn].max())
146 | 
147 | def normalize_predictions(predictions, normalization_config):
148 |     if normalization_config is None:
149 |         return predictions
150 |     else:
151 |         norm_func = globals()[normalization_config.pop('type')]
152 | 
153 |         return norm_func(predictions, **normalization_config)
154 |         
155 | 
156 | def get_default_values(default_values, names):
157 |     """
158 |     Get dictionary of default values
159 |     """
160 |     def_values = dict()
161 |     for name in names:
162 |         def_values[name] = default_values.get(name, DEFAULT_VALUES[name])
163 |     return def_values
164 | 
165 | def get_all_output_names(names, error_on_conflicting_names=False):
166 |     """Get all output names from list of output names of the models
167 |     """
168 | 
169 |     tempo_options = [('beat_period', ),
170 |                      ('beat_period_log', ),
171 |                      ('beat_period_ratio', 'beat_period_mean'),
172 |                      ('beat_period_ratio_log', 'beat_period_mean'),
173 |                      ('beat_period_standardized', 'beat_period_mean', 'beat_period_std')]
174 | 
175 |     # Use the simplest parameters
176 |     dynamics_params = ('velocity', )
177 |     tempo_params = ('beat_period', )
178 |     
179 |     # Give priority to models with onset-wise parameters
180 |     if 'velocity_trend' in names or 'velocity_dev' in names:
181 |         dynamics_params = ('velocity_trend', 'velocity_dev')
182 |         if 'velocity' in names:
183 |             if error_on_conflicting_names:
184 |                 raise ValueError('Invalid combination of dynamics parameters')
185 | 
186 |     # overlap between names and options as the cardinality of the intersection 
187 |     tp_overlap = np.array([len(set(option).intersection(names)) for option in tempo_options])
188 | 
189 |     # if no tempo param is predicted, choose the simplest parameter
190 |     if np.all(tp_overlap == 0):
191 |         tempo_params = tempo_options[0]
192 | 
193 |     else:
194 |         best_option = np.where(tp_overlap == tp_overlap.max())[0]
195 | 
196 |         if len(best_option) > 1:
197 |             if error_on_conflicting_names:
198 |                 raise ValueError('Invalid combination of tempo parameters')
199 | 
200 |             # if 'beat_period_mean' in names and 'beat_period_std' not in names:
201 |             #     tempo_params = tempo_options[2]
202 |             
203 |         tempo_params = tempo_options[best_option[0]]
204 | 
205 |     params = dynamics_params + tempo_params + ('timing', 'articulation_log')
206 | 
207 |     return params
208 | 
209 | def standardize(x, mean, std):
210 |     x_mean = x.mean()
211 |     x_std = max(x.std(), 1e-6)
212 |     # standardize
213 |     x_hat = (x - x_mean) / x_std
214 |     return (std * x_hat) + mean
215 | 
216 | def minmax(x, lowest, highest):
217 |     x_max = x.max()
218 |     x_min  = x.min()
219 | 
220 |     if np.isclose(x_max, x_min):
221 |         x_hat = np.zeros_like(x)
222 |     else:
223 |         x_hat = (x - x_min) / (x_max - x_min)
224 | 
225 |     return (highest - lowest) * (x_hat) + lowest
226 | 
227 | def scaled_tanh(x, scale):
228 |     return scale * np.tanh(x)
229 | 
230 | def constant(x, value):
231 |     return np.ones_like(x) * value
232 | 
````

### bin/render_performance.py

````py
1   | #!/usr/bin/env python
2   | """
3   | This program generates an expressive performance of an input music score (in any 
4   | format supported by the Partitura package) using a (trained) predictive model.
5   | 
6   | TODO
7   | ----
8   | * Export performance in the text-based format used for the Con Espressione! Exhibit
9   | * Plot predictions
10  | """
11  | import argparse
12  | import json
13  | import logging
14  | import os
15  | import subprocess
16  | 
17  | 
18  | import numpy as np
19  | import torch
20  | 
21  | from partitura import save_performance_midi, save_match
22  | from partitura.score import (
23  |     expand_grace_notes,
24  |     unfold_part_maximal,
25  |     remove_grace_notes,
26  | )
27  | from partitura.musicanalysis import make_note_feats
28  | 
29  | from basismixer import TOY_MODEL_CONFIG
30  | from basismixer.performance_codec import get_performance_codec
31  | from basismixer.predictive_models import FullPredictiveModel, construct_model
32  | from basismixer.utils import (
33  |     sanitize_performed_part,
34  |     post_process_predictions,
35  |     get_default_values,
36  |     get_all_output_names,
37  |     load_score,
38  |     DEFAULT_VALUES,
39  |     RENDER_CONFIG,
40  | )
41  | 
42  | logging.basicConfig(level=logging.INFO)
43  | import sys
44  | 
45  | LOGGER = logging.getLogger(__name__)
46  | LOGGER.addHandler(logging.StreamHandler(sys.stdout))
47  | 
48  | 
49  | def load_model(model_config, default_values=DEFAULT_VALUES):
50  |     """
51  |     Load a saved model
52  | 
53  |     Parameters
54  |     ----------
55  |     model_config : iterable
56  |         A list of tuples each containing the filename of the config file of the model
57  |         and the filename of the parameters of the model.
58  |     default_values : dict
59  |         Default values for the parameters not included in the trained model(s) (e.g., the models
60  |         might just be predicting velocity, and the rest of the parameters (beat_period, timing, etc.)
61  |         will be set to these parameters.
62  | 
63  |     Returns
64  |     -------
65  |     full_model : basismixer.predictive_models.FullPredictiveModel
66  |        An instance of a FullPredictiveModel for generating expressive performances.
67  |     output_names : list
68  |        List of the expressive parameters included in the models loaded from `model_config`.
69  |     """
70  | 
71  |     # Load the models
72  |     models = []
73  |     for con, par in model_config:
74  |         # Load config file
75  |         model_config = json.load(open(con))
76  |         # Load the parameters
77  |         params = torch.load(
78  |             par, map_location=torch.device("cpu"), weights_only=False
79  |         )["state_dict"]
80  |         # Construct the model according to its configuration and set the parameters
81  |         model = construct_model(model_config, params)
82  |         # append the model to the list of models
83  |         models.append(model)
84  | 
85  |     # Get all output names (expressive parameters) predicted by the models
86  |     output_names = list(
87  |         set(
88  |             [name for out_name in [m.output_names for m in models] for name in out_name]
89  |         )
90  |     )
91  |     # Get the name of the inputs (basis functions) included in the models
92  |     input_names = list(
93  |         set([name for in_name in [m.input_names for m in models] for name in in_name])
94  |     )
95  |     input_names.sort()
96  |     output_names.sort()
97  | 
98  |     # Get the appropriate list of expressive parameters for generating a performance
99  |     all_output_names = get_all_output_names(output_names)
100 |     # Get the default values for those parameters not predicted by the loaded models
101 |     def_values = get_default_values(default_values, all_output_names)
102 |     # Construct the full model
103 |     full_model = FullPredictiveModel(
104 |         models=models,
105 |         input_names=input_names,
106 |         output_names=all_output_names,
107 |         default_values=def_values,
108 |     )
109 |     # Set of expressive parameters not included in the predicted models
110 |     not_in_model_names = set(all_output_names).difference(output_names)
111 | 
112 |     LOGGER.info(
113 |         "Trained models include the following parameters:\n"
114 |         + "\n".join(output_names)
115 |         + "\n\n"
116 |         "The following parameters will use default values:\n"
117 |         + "\n"
118 |         + "\n".join(
119 |             ["{0}:{1:.2f}".format(k, default_values[k]) for k in not_in_model_names]
120 |         )
121 |     )
122 | 
123 |     return full_model, output_names
124 | 
125 | 
126 | def compute_basis_from_score(score_fn, input_names):
127 |     """
128 |     Load a score and extract input score features through the basis functions
129 | 
130 |     Parameters
131 |     ----------
132 |     score_fn : str
133 |         Filename of the score. Must be in one of the formats supported by partitura.
134 |     input_names : list
135 |         List of input basis functions to extract score features. See `basismixer.basisfunctions`
136 |         for the full list of functions supported
137 | 
138 |     Returns
139 |     -------
140 |     basis : np.ndarray
141 |         A 2D array with dimensions (n_notes, n_basis_functions), where n_notes is the number of
142 |         notes in the score and n_basis_functions == len(input_names) is the number of basis
143 |         functions. Each i-th row in this array corresponds to the basis functions evaluated for the
144 |         i-th note in the score. The order of the notes is the same as in `part.notes_tied` (see below).
145 |     part : partitura.score.Part
146 |         A `Part` object representing the score.
147 |     """
148 |     # Load score
149 |     part = load_score(score_fn)
150 |     # Delete grace notes
151 |     remove_grace_notes(part)
152 |     # Expand grace notes
153 |     # TODO: perhaps give grace notes a temporal order besides just expanding the duration?
154 |     # expand_grace_notes(part)
155 |     # part = unfold_part_maximal(part)
156 | 
157 |     # Compute basis functions
158 |     # Newer partitura versions renamed `*_basis` functions to `*_feature`.
159 |     # Translate requested names, and translate returned names back.
160 |     import partitura.musicanalysis.note_features as _nf
161 | 
162 |     requested = []
163 |     for bf in set(bf.split(".")[0] for bf in input_names):
164 |         if hasattr(_nf, bf):
165 |             requested.append(bf)
166 |             continue
167 |         new_bf = bf.replace("_basis", "_feature")
168 |         if hasattr(_nf, new_bf):
169 |             requested.append(new_bf)
170 |         else:
171 |             LOGGER.warning("Basis function %s not available; using zeros", bf)
172 |     _basis, bf_names = make_note_feats(part, requested)
173 |     bf_names = [n.replace("_feature", "_basis") for n in bf_names]
174 |     basis = np.zeros((len(_basis), len(input_names)))
175 |     for i, n in enumerate(input_names):
176 |         try:
177 |             ix = bf_names.index(n)
178 |         except ValueError:
179 |             continue
180 |         basis[:, i] = _basis[:, ix]
181 | 
182 |     return basis, part
183 | 
184 | 
185 | def predict(model_config, score_fn, default_values=DEFAULT_VALUES):
186 |     """
187 |     Main method for predicting a performance.
188 | 
189 |     Parameters
190 |     ----------
191 |      model_config : iterable
192 |         A list of tuples each containing the filename of the config file of the model
193 |         and the filename of the parameters of the model.
194 |     score_fn : str
195 |         Filename of the score. Must be in one of the formats supported by partitura.
196 |     default_values : dict
197 |         Default values for the parameters not included in the trained model(s) (e.g., the models
198 |         might just be predicting velocity, and the rest of the parameters (beat_period, timing, etc.)
199 |         will be set to these parameters.
200 | 
201 |     Returns
202 |     -------
203 |     predictions : structured array
204 |         Numpy structured array containing the predictions by the model. The fields are the names
205 |         of the parameters specified by the `model`.
206 |     model : basismixer.predictive_models.FullPredictiveModel
207 |        An instance of a FullPredictiveModel for generating expressive performances.
208 |     part : partitura.score.Part
209 |         A `Part` object representing the score.
210 |     """
211 |     # Load predictive model
212 |     model, predicted_parameter_names = load_model(
213 |         model_config, default_values=DEFAULT_VALUES
214 |     )
215 | 
216 |     # Compute score representation
217 |     basis, part = compute_basis_from_score(score_fn, model.input_names)
218 | 
219 |     # Score positions for each note in the score
220 |     score_onsets = part.beat_map([n.start.t for n in part.notes_tied])
221 | 
222 |     # make predictions
223 |     predictions = model.predict(basis, score_onsets)
224 | 
225 |     return predictions, model, part
226 | 
227 | 
228 | if __name__ == "__main__":
229 | 
230 |     parser = argparse.ArgumentParser(
231 |         "Render a piano performance of a given score file " "and save it as a MIDI file"
232 |     )
233 | 
234 |     parser.add_argument(
235 |         "score_fn",
236 |         help="Score file (MusicXML, MIDI or formats supported by MuseScore 3)",
237 |     )
238 |     parser.add_argument("midi_fn", help="Output MIDI file")
239 |     parser.add_argument(
240 |         "--model-config",
241 |         "-c",
242 |         help="JSON file specifying the configuration and parameters of the model",
243 |     )
244 |     parser.add_argument(
245 |         "--default-values",
246 |         "-d",
247 |         help="JSON file specifying the default values for rendering the performance",
248 |         default=None,
249 |     )
250 |     parser.add_argument(
251 |         "--render-config",
252 |         "-r",
253 |         help="JSON file specifying the configuration for post-processing the generated performance",
254 |         default=None,
255 |     )
256 |     parser.add_argument(
257 |         "--save-match",
258 |         "-m",
259 |         help="Export Score-Performance alignment in Matchfile format",
260 |         action="store_true",
261 |         default=False,
262 |     )
263 | 
264 |     args = parser.parse_args()
265 |     # Use toy model if no model is given
266 |     if args.model_config is None:
267 |         model_config = TOY_MODEL_CONFIG
268 |     else:
269 |         model_config = json.load(open(args.model_config))
270 |     # Use default config files if not given
271 |     if args.default_values is None:
272 |         default_values = DEFAULT_VALUES
273 |     else:
274 |         default_values = json.load(open(args.default_values))
275 | 
276 |     if args.render_config is None:
277 |         render_config = RENDER_CONFIG
278 |     else:
279 |         render_config = json.load(open(rendering_config))
280 | 
281 |     # Predict performance
282 |     preds, model, part = predict(
283 |         model_config=model_config, score_fn=args.score_fn, default_values=default_values
284 |     )
285 |     # Post process predictions
286 |     post_process_predictions(preds, render_config)
287 | 
288 |     # decode predictions
289 |     perf_codec = get_performance_codec(model.output_names)
290 |     predicted_ppart = perf_codec.decode(
291 |         part=part, parameters=preds, return_alignment=args.save_match
292 |     )
293 | 
294 |     if args.save_match:
295 |         predicted_ppart, alignment = predicted_ppart
296 | 
297 |     # Sanitize part
298 |     sanitize_performed_part(predicted_ppart)
299 | 
300 |     # Save MIDI file
301 |     save_performance_midi(predicted_ppart, args.midi_fn)
302 | 
303 |     if args.save_match:
304 |         save_match(
305 |             alignment=alignment,
306 |             ppart=predicted_ppart,
307 |             spart=part,
308 |             out=args.midi_fn.replace(".mid", ".match"),
309 |             piece=os.path.basename(args.score_fn),
310 |             performer="Basis Mixer",
311 |         )
312 | 
````

### README.md

````md
1   | # basismixer
2   | The Basis Mixer is an implementation of the [Basis Function Modeling framework for musical expression](http://www.carloscancinochacon.com/documents/online_extras/phd_thesis/basis_function_models.html). 
3   | 
4   | The basic idea in this framework is that structural properties of a musical piece (given as a score), which are believed to be relevant for performance decisions, can be modeled in a simple and uniform way via so-called basis functions: numeric features that capture specific aspects of a musical note and its surroundings. A predictive model of performance can then predict appropriate patterns for expressive performance dimensions such as tempo, timing, dynamics and articulation from these basis functions.
5   | 
6   | ## Setup
7   | 
8   | The easiest way to install the basismixer package is with pip.
9   | 
10  | ```bash
11  | git clone https://github.com/OFAI/basismixer.git
12  | pip install ./basismixer
13  | ```
14  | 
15  | Optionally, we include a [Conda](https://docs.conda.io/en/latest/miniconda.html) environment for setting all of the dependencies of the package.
16  | 
17  | ```bash
18  | git clone https://github.com/OFAI/basismixer.git
19  | cd basismixer
20  | conda env create -f environment.yml
21  | ```
22  | 	
23  | 
24  | 
25  | ## Usage
26  | 
27  | Here is a quick guide for using this package. 
28  | 
29  | ### Tutorial
30  | 
31  | We prepared a collection of Jupyter notebooks demonstrating this package, which can be found [here](https://github.com/mgrachten/basismixer-notebooks). These notebooks were presented during the tutorial [*Computational Modeling of Musical Expression: Perspectives, Datasets, Analysis and Generation*](https://ismir2019.ewi.tudelft.nl/?q=node/39) presented at the ISMIR 2019 conference in Delft, the Netherlands. You can test these notebooks [online](https://mybinder.org/v2/gh/mgrachten/basismixer-notebooks/master).
32  | 
33  | 
34  | ### Generating an Expressive Performance
35  | 
36  | If the package was set up using the provided conda environment, remember to first activate the environment:
37  | 
38  | ```bash
39  | conda activate basismixer
40  | ```
41  | 
42  | To generate an expressive performance
43  | 
44  | ```bash
45  | cd path/to/basismixer
46  | ./bin/render_piece [OPTIONS] score_file midi_file.mid
47  | ```
48  | 
49  | The score (`score_file`) can be in one of the formats supported by the [partitura package](https://partitura.readthedocs.io/en/latest/). 
50  | 
51  | This repository includes a small model trained on the Vienna 4x22 dataset. This model was prepared for the tutorial on Computational Models of Expressive Performance presented at the ISMIR 2019. **This is a demonstration model and is not intended to represent the state-of-the-art.**
52  | 
53  | For more help see
54  | 
55  | ```bash
56  | ./bin/render_piece -h
57  | ```
58  | 
59  | ### Training a Model
60  | See notebook [`03_predictive_models.ipynb`](https://github.com/mgrachten/basismixer-notebooks/blob/master/03_predictive_models.ipynb) in the tutorial.
61  | 
62  | ## Citing this work
63  | 
64  | * C. E. Cancino-Chacón and M. Grachten (2016) The Basis Mixer: A Computational Romantic Pianist (2016) In *Late Breaking/Demo at the 17th International Society for Music Information Retrieval Conference (ISMIR 2016)*. New York, New York, USA [(pdf)](http://www.carloscancinochacon.com/documents/extended_abstracts/CancinoGrachten-ISMIR2016-LBD-ext-abstract.pdf)
65  | 
66  | 	```bibtex
67  | 	@inproceedings{CancinoChacon:2016wi,
68  | 		Address = {New York, NY, USA},
69  | 		Author = {Cancino-Chac{\'o}n, Carlos Eduardo and Grachten, Maarten},
70  | 		Booktitle = {Proceedings of the Late Breaking/ Demo Session, 17th International Society for Music Information Retrieval Conference (ISMIR 2016)},
71  | 		Title = {{The Basis Mixer: A Computational Romantic Pianist}},
72  | 		Year = {2016}}
73  | 	```
74  | 
75  | * C. E. Cancino-Chacón, T. Gadermaier, G. Widmer and M. Grachten (2017) An Evaluation of Linear and Non-linear Models of Expressive Dynamics in Classical Piano and Symphonic Music. *Machine Learning* **109**, 887–909. [(link)](https://doi.org/10.1007/s10994-017-5631-y)
76  | 
77  | 	```bibtex
78  | 	@article{CancinoChaconEtAl:2017,
79  | 		Author = {Cancino-Chac{\'o}n, Carlos Eduardo and Gadermaier, Thassilo and Widmer, Gerhard and Grachten, Maarten},
80  | 		Journal = {Machine Learning},
81  | 		Number = {6},
82  | 		Pages = {887--909},
83  | 		Title = {{An Evaluation of Linear and Non-linear Models of Expressive Dynamics in Classical Piano and Symphonic Music}},
84  | 		Volume = {106},
85  | 		doi = {10.1007/s10994-017-5631-y},
86  | 		Year = {2017}}
87  | 	```
88  | 	
89  | 
90  | * C. E. Cancino-Chacón (2018) *Computational Modeling of Expressive Music Performance with Linear and Non-linear Basis Function Models*. PhD thesis. Johannes Kepler University Linz, Austria [(pdf)](http://www.carloscancinochacon.com/documents/thesis/Cancino-JKU-2018.pdf)
91  | 
92  | 	```bibtex
93  | 
94  | 	@phdthesis{Cancino2018thesis,
95  | 		Address = {Austria},
96  | 		Author = {Cancino-Chac\'on, Carlos Eduardo},
97  | 		Month = {December},
98  | 		School = {Johannes Kepler University Linz},
99  | 		Title = {{Computational Modeling of Expressive Music Performance with Linear and Non-linear Basis Function Models}},
100 | 		Year = {2018}}
101 | 	```
102 | 
103 | ## License
104 | 
105 | The code in this package is licensed under the GNU General Public License v3 (GPLv3). For details, please see the [LICENSE](https://github.com/OFAI/basismixer/blob/develop/LICENSE) file. 
106 | 
107 | The data and sample trained models included in this repository (e.g., the models in `basismixer/assets/sample_models`) are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
108 | 
109 | Data and model files usually have (but are not limited to) .npy, .npz, .h5, .hdf5, .pkl, .pth or .mat file extensions.
110 | 
111 | If you want to include any of these files (or a variation or modification thereof) or technology which utilizes them in a commercial product, please contact [Gerhard Widmer](https://www.jku.at/en/institute-of-computational-perception/about-us/people/gerhard-widmer/).
112 | 
113 | ## Acknowledgements
114 | 
115 | This research has received funding from the European Research Council (ERC) under the European Union's Horizon 2020 research and innovation programme under grant agreement No. 670035 (project [*Con Espressione*](https://www.jku.at/en/institute-of-computational-perception/research/projects/con-espressione/)).
116 | 
117 | <p align="center">
118 |   <img src="https://www.jku.at/fileadmin/_processed_/4/3/csm_erc_eu_8b7e33136b.png" />
119 | </p>
120 | 
121 | 
````

### requirements.txt

````txt
1 | lxml>=4.5
2 | scipy>=1.2
3 | numpy>=1.16
4 | torch>=1.3
5 | tqdm>=4.43
6 | git+https://github.com/OFAI/partitura.git@main
7 | 
````

### tmp/rust-migration-analysis.md

````md
1   | ## Short answer
2   | 
3   | For a **render-only Rust app** — MusicXML in, expressive MIDI out, using the bundled model — you would **not** port all of partitura, but the partitura replacement would still be **the largest single chunk of the project, bigger than basismixer's own logic**. Roughly: of the ~32,600 lines in the installed partitura (v1.3.0), you'd reimplement the *behaviour* of maybe **15–25% of it** (~4,000–7,000 lines of Rust equivalent), yet that subset accounts for perhaps **60–70% of the porting effort**, because it's where all the messy real-world score semantics live. Basismixer's own core (codec + model + rendering) is comparatively small and mechanical.
4   | 
5   | If instead "core logic" includes **training** on human-performance datasets, the answer jumps to "most of the partitura I/O stack plus a deep-learning training framework" — that's a different order of project, and I'd recommend against it (see the scoping table at the end).
6   | 
7   | ## What the render path actually uses from partitura
8   | 
9   | Tracing `bin/render_performance.py` and its dependencies, the render path touches exactly five partitura capabilities:
10  | 
11  | **1. Score loading into a `Part` object.** `load_score` tries MusicXML, then score-MIDI, then anything MuseScore can convert, then a Python-pickle format:
12  | ```36:60:basismixer/utils/music.py
13  |     part = None
14  |     # Load MusicXML
15  |     try:
16  |         return _to_part(load_musicxml(score_fn, force_note_ids='keep'))
17  |     except:
18  |         pass
19  |     # Load MIDI
20  |     try:
21  |         return _to_part(load_score_midi(score_fn, assign_note_ids=True))
22  |     except:
23  |         pass
24  |     # Load MuseScore
25  |     try:
26  |         return _to_part(load_via_musescore(score_fn, force_note_ids='keep'))
27  |     except:
28  |     50|        pass
29  |     # Load a part in compressed pickle format
30  |     try:
31  |         part = load_pyc_bz(score_fn)
32  |         if isinstance(part, Part):
33  |             return part
34  |         else:
35  |             part = None
36  |     except:
37  |         pass
38  |     if part is None:
39  |         raise ValueError('The score is not in one of the supported formats')
40  | ```
41  | In Rust you can immediately drop two of these: the pickle format is Python-specific by definition, and `load_via_musescore` is just shelling out to an external binary (you could keep that as an optional shell-out, but it's not a port). That leaves MusicXML (and optionally score-MIDI) as the real work.
42  | 
43  | **2. A score data model with timeline arithmetic.** Everything downstream leans on `part.notes_tied` (notes with ties resolved), `part.beat_map` (converting score positions to beats through time-signature changes), `part.quarter_map`, `iter_all(...)` over typed score objects (`Tempo`, `TimeSignature`, `Slur`, `Fermata`, direction classes), and `merge_parts` for multi-part scores. Partitura's `score.py` is 4,916 lines; you need maybe a third of its *concepts*, but they are the load-bearing third: divisions→beats conversion, tie merging, grace-note handling, multi-voice/staff timelines.
44  | 
45  | **Crucially, you should not port partitura's class hierarchy** — you'd define a minimal Rust score representation (`struct Score { notes, directions, time_signatures, slurs, fermatas, … }` with ties already resolved and onsets pre-converted to beats/quarters) that holds exactly what the features and codec need. Porting the generic `TimedObject`/timeline machinery faithfully would be wasted effort.
46  | 
47  | **3. Note-feature (basis function) extraction.** This is the deepest dependency. The render path calls `make_note_feats` and aligns its output columns to the model's expected input names, zero-filling anything missing:
48  | ```158:182:basismixer/bin/render_performance.py
49  |     import partitura.musicanalysis.note_features as _nf
50  | 
51  |     requested = []
52  |     for bf in set(bf.split(".")[0] for bf in input_names):
53  |         if hasattr(_nf, bf):
54  |             requested.append(bf)
55  |             continue
56  |         new_bf = bf.replace("_basis", "_feature")
57  |         if hasattr(_nf, new_bf):
58  |             requested.append(new_bf)
59  |         else:
60  |             LOGGER.warning("Basis function %s not available; using zeros", bf)
61  |     _basis, bf_names = make_note_feats(part, requested)
62  |     bf_names = [n.replace("_feature", "_basis") for n in bf_names]
63  |     basis = np.zeros((len(_basis), len(input_names)))
64  |     for i, n in enumerate(input_names):
65  |         try:
66  |             ix = bf_names.index(n)
67  |         except ValueError:
68  |             continue
69  |         basis[:, i] = _basis[:, ix]
70  | ```
71  | For the **bundled model** you only need 9 of partitura's ~17 feature families — the ones named in its config (pitch, loudness directions, tempo directions, articulation, duration, slur, fermata, grace, metrical position):
72  | ```10:49:basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/config.json
73  |     "input_names": [
74  |       "polynomial_pitch_basis.pitch",
75  |       "polynomial_pitch_basis.pitch^2",
76  |       "polynomial_pitch_basis.pitch^3",
77  |       "loudness_direction_basis.mf",
78  |       "loudness_direction_basis.loudness_incr",
79  |       "loudness_direction_basis.loudness_decr",
80  |       "loudness_direction_basis.pp",
81  |       "loudness_direction_basis.p",
82  |       "loudness_direction_basis.f",
83  |       "loudness_direction_basis.sf",
84  |       "loudness_direction_basis.ff",
85  |       "tempo_direction_basis.andante",
86  |       "tempo_direction_basis.andantino",
87  |       "tempo_direction_basis.lento",
88  |       "tempo_direction_basis.tempo_decr",
89  |       "articulation_basis.accent",
90  |       "articulation_basis.staccato",
91  |       "duration_basis.duration",
92  |       "slur_basis.slur_incr",
93  |       "slur_basis.slur_decr",
94  |       "fermata_basis.fermata",
95  |       "grace_basis.grace_note",
96  |       "grace_basis.n_grace",
97  |       "grace_basis.grace_pos",
98  |       "metrical_basis.metrical_3_4_0",
99  |       "metrical_basis.metrical_3_4_1",
100 |       "metrical_basis.metrical_3_4_weak",
101 |       "metrical_basis.metrical_3_4_2",
102 |       "metrical_basis.metrical_6_8_0",
103 |       "metrical_basis.metrical_6_8_weak",
104 |       "metrical_basis.metrical_6_8_2",
105 |       "metrical_basis.metrical_6_8_3",
106 |       "metrical_basis.metrical_6_8_5",
107 |       "metrical_basis.metrical_6_8_1",
108 |       "metrical_basis.metrical_6_8_4",
109 |       "metrical_basis.metrical_2_4_0",
110 |       "metrical_basis.metrical_2_4_weak",
111 |       "metrical_basis.metrical_2_4_1"
112 |     ],
113 | ```
114 | That's roughly 600 of `note_features.py`'s 1,180 lines, plus its `ensure_notearray` helper from the 3,356-line `utils/music.py`. But note these aren't all simple flags: direction features (loudness/tempo) involve an *activation over time* — a crescendo ramps from its start to its end and sustains until the next constant direction — so the Rust versions need the direction start/end semantics from the score model, not just per-note labels. If you want to support *arbitrary* user-trained models later, the feature surface grows to all of `note_features.py` plus more of the note-array machinery.
115 | 
116 | **4. MusicXML parsing.** Partitura's importer is 1,675 lines plus a 543-line direction-text parser (`directions.py`, which is what turns "Allegro molto" or "rit." into typed direction objects). A Rust version needs the subset that feeds the score model and features: parts/staves/voices, `backup`/`forward`, chords, ties, grace notes, divisions changes, dynamics and direction words, metronome marks, slurs, articulations, fermatas, time signatures. Generic XML parsing comes from a crate (`roxmltree`/`quick-xml`); the *musical* interpretation is the port. This is the single biggest work item — I'd budget 40–50% of the partitura-side effort here. Restricting to "well-formed piano MusicXML as exported by MuseScore/Finale/Sibelius" keeps it tractable; full MusicXML spec compliance is a project in itself.
117 | 
118 | **5. MIDI (and optionally match-file) writing.** `PerformedPart` is a thin data holder, and `save_performance_midi`'s actual note-writing logic is ~140 lines. In Rust this is small: use an existing SMF crate or hand-roll it (it's a simple format — a few hundred lines worst case, and as discussed in your previous question you'd likely write a custom exporter anyway if you add tempo maps). `save_match` is only needed if you keep the `--save-match` flag.
119 | 
120 | ## What is *not* partitura, but also blocks "no Python"
121 | 
122 | Two things, neither huge for inference:
123 | 
124 | - **PyTorch.** The bundled model is a bidirectional GRU (128 units) + dense layer, with standardisation buffers, saved as a PyTorch pickle:
125 | ```114:124:basismixer/predictive_models/architectures.py
126 |         self.rnn = recurrent_unit(input_size, self.recurrent_size,
127 |                           self.n_layers,
128 |                           batch_first=batch_first, dropout=dropout,
129 |                           bidirectional=self.bidirectional)
130 |         dense_in_features = (self.recurrent_size * 2 if
131 |                              self.bidirectional else self.recurrent_size)
132 |         self.dense = nn.Linear(in_features=dense_in_features,
133 |                                out_features=self.hidden_size)
134 |         self.dense_nl = get_nonlinearity(dense_nl)
135 |         self.output = nn.Linear(in_features=self.hidden_size,
136 |                                 out_features=output_size)
137 | ```
138 | For a fixed, tiny architecture like this, hand-rolling GRU + feed-forward inference in Rust (a few hundred lines, plain matrix math) is entirely feasible and avoids dragging in a runtime; alternatively export the weights once to ONNX/safetensors and use a Rust ML runtime (`candle`, `burn`, or ONNX Runtime bindings — native libraries, but no Python). Either way you need a **one-time weight-export step** from the `.pth` file; if "no Python" must hold even at build time, ship the exported weights as a data file produced once, now. Supporting arbitrary model configs from JSON (as `construct_model` does via dynamic imports) means a small registry of {FeedForward, GRU, LSTM} implementations rather than reflection.
139 | - **NumPy/SciPy.** NumPy maps to plain Rust vectors/`ndarray`. SciPy is only used on the *encode* (training) side of the codec (tempo-curve interpolation); the decode path used in rendering is elementary arithmetic, so nothing is needed there.
140 | 
141 | Basismixer's own render-path code (`performance_codec.py` decode half, `predictive_models/base.py` + `architectures.py`, `utils/*`, the CLI) is ~2,000 lines of Python and ports mechanically — the codec's structured arrays become Rust structs, the onsetwise/notewise reshaping is index bookkeeping.
142 | 
143 | ## Scoping options
144 | 
145 | | Scope | Partitura to reimplement | Rough size | Verdict |
146 | |---|---|---|---|
147 | | Input pre-digested (notes+directions as JSON from elsewhere) | Feature functions only, against your own structs | ~500–800 lines | Trivialises it — but pushes MusicXML parsing onto someone else |
148 | | **Render-only, bundled model, MusicXML→MIDI** | Score IR + MusicXML subset + directions parser + 9 feature families + MIDI writer | **~4–7k lines Rust; partitura-subset ≈ ⅔ of the effort** | The sensible target; prototype in 1–2 weeks for clean piano scores, several more for broad MusicXML parity |
149 | | Render-only, arbitrary models/formats (score-MIDI in, all feature families, match export) | Most of `note_features.py`, `importmidi.py`, match writers | ~8–12k lines | Months-scale tail of edge cases |
150 | | Full parity incl. training (`make_datasets`, match/ASAP loaders, repeat unfolding, grace expansion, PyTorch training) | Most of `io/` (match-file format alone is ~4,500 lines across versions) + a Rust autodiff training stack | 20k+ lines | Don't. Keep training in Python, export weights, do inference in Rust |
151 | 
152 | One correctness caveat whichever scope you choose: numeric parity with the Python original is not automatic. Feature values feed a trained network, so small differences (e.g. how metrical position is computed under a time-signature change, or the current Python behaviour of zero-filling model inputs that the installed partitura no longer produces, like `pitch^2`) change the output. Budget for golden-file tests: run the Python pipeline on a corpus of scores, dump the basis matrices and output MIDIs, and diff the Rust outputs against them.
153 | 
154 | **Bottom line:** you don't port partitura — you reimplement a focused slice of it (score model + MusicXML import + note features), and that slice, not basismixer itself, is the bulk of the work. Keep the boundary at "train in Python, infer in Rust" and it's a very doable single-developer project; try to take training too and it stops being one.
155 | 
156 | ---
157 | 
158 | ## Short answer
159 | 
160 | Yes — both help, but asymmetrically:
161 | 
162 | - **[`midly`](https://docs.rs/midly/latest/midly/) is close to a complete win** for the MIDI side. It removes essentially all of the Standard MIDI File mechanics from the port.
163 | - **[`musicxml`](https://docs.rs/musicxml/latest/musicxml/) helps substantially, but only with the first half of MusicXML import**: turning XML bytes into typed MusicXML elements. It does *not* give you partitura's semantic score model — timelines, tied notes, beat positions, directions, and features are still yours to build.
164 | 
165 | Using both, I'd revise the earlier render-only estimate from ~4,000–7,000 lines of Rust down to roughly **3,000–5,500**, i.e. they save maybe **15–25% of the total project**, concentrated in the I/O layers. The hard core (score semantics + feature extraction + model) is untouched by either crate.
166 | 
167 | ## What each crate removes — and what it leaves
168 | 
169 | | Layer (from the previous analysis) | With the crate | Still yours |
170 | |---|---|---|
171 | | MusicXML bytes → elements | ✅ `musicxml`: `read_score_partwise()` returns a fully typed `ScorePartwise` tree; claims full MusicXML 4.0 coverage; handles raw `.musicxml` and compressed `.mxl`; partwise/timewise conversion built in | — |
172 | | Elements → musical timeline | ❌ Not addressed. The crate's types mirror the XML tags literally (`Note`, `Direction`, `Attributes`, `Metronome`, `Notations`, `Slur`, `Fermata`, …) | Walking measures per part; maintaining a time cursor through `divisions` changes, `<backup>`/`<forward>`, `<chord/>`; resolving ties into tied notes; grace-note sequences; staff/voice handling; merging parts; building beat/quarter maps from time signatures |
173 | | Direction text → meaning | ❌ Exposes `Direction` contents (words, dynamics, metronome, wedges) as data | Classifying "Andante" / "rit." / crescendo wedges into *constant vs. increasing/decreasing tempo/loudness directions* with start/end spans — the equivalent of partitura's 543-line `directions.py`, though you'd only implement the vocabulary the features actually consume (~150 lines) |
174 | | Note array + basis features | ❌ | All of it: computing per-note pitch/duration-beat/metrical-position, then the 9 feature families the bundled model uses |
175 | | MIDI file writing | ✅ `midly`: `Smf::save()` / `write_std()`, delta-time encoding, `MetaMessage::Tempo(u24)`, `Timing::Metrical` ticks-per-beat | Computing absolute tick positions (and, per your tempo-map question, inserting `set_tempo` events at section boundaries — trivially supported by midly, it's just another track event) |
176 | | Score-MIDI *input* (if supported) | ✅ File parsing: tracks, note on/off, tempo map, time signatures | Pairing note on/off, converting ticks+tempo map → beat positions, deciding part/voice from track/channel |
177 | | Match-file export (optional) | ❌ Neither crate | Only if you keep `--save-match` |
178 | 
179 | So the shape of the Rust app becomes:
180 | 
181 | ```
182 | musicxml crate ──► [YOUR converter: elements ──► semantic Score IR]
183 |                         ──► [YOUR features + codec + GRU inference]
184 |                         ──► midly crate ──► .mid
185 | ```
186 | 
187 | The converter in the middle is essentially "the useful third of partitura's `score.py` + the musical interpretation half of `importmusicxml.py`," but written against clean typed Rust structs instead of XML — which is genuinely much pleasanter than parsing XML yourself with `roxmltree`/`quick-xml`. That difference is worth real time: I'd estimate `musicxml` removes **40–50% of the MusicXML front-end work**, just not the semantic half.
188 | 
189 | ## Caveats worth a spike before committing
190 | 
191 | 1. **Maturity asymmetry.** `midly` is battle-tested: v0.5.3, ~917k downloads, 108 dependents. Its last release was January 2023, but that's low-risk — the SMF spec doesn't change, and the crate is essentially complete. `musicxml` is young: created June 2024, latest release 1.1.2 (November 2024), ~25k downloads, 6 dependents. The "full standard" claim comes from a small, recent codebase, so validate it against *your* corpus — especially MuseScore exports with multiple voices, `<backup>`, nested tuplets, and direction-heavy scores — with the basis-matrix golden tests against the Python pipeline that I mentioned last time. If it chokes on some exporter's quirks, your fallback (hand-rolled parsing over a generic XML crate) is the part you were trying to avoid, so test early.
192 | 2. **Lifetimes in `midly`.** Parsed `Smf<'a>` borrows the input buffer (zero-copy). That's fine for reading; for *writing* you construct owned `TrackEvent`s, and since tempo values are plain integers (not borrowed byte strings), output construction has no lifetime friction.
193 | 3. **Neither crate touches the two hardest correctness risks** from before: numeric parity of the feature functions (direction activation ramps, metrical position under time-signature changes) and MusicXML interpretation edge cases (what counts as the "same onset," how ties chain across measures). Those remain your code and your tests regardless.
194 | 4. Pin exact versions (`musicxml = "1.1"`, `midly = "0.5"`) and vendor your golden-file tests against them, since `musicxml` at 1.x may still evolve its API.
195 | 
196 | ## Verdict
197 | 
198 | Definitely use both. `midly` reduces the MIDI layer to a solved problem (~100–200 lines of glue instead of ~500), and `musicxml` converts the MusicXML layer from "write an XML parser *and* a musical interpreter" into just "write a musical interpreter over typed structs." What neither does is shrink the semantic core — score timeline, features, model — which was always the majority of the port. Net effect: the project gets maybe a week shorter and noticeably less risky at the edges, but the centre of gravity of the work stays where it was.
````
