# Production Sobol results at N=256

**4,096 geological runs completed: 2,048 per scenario, zero failed and zero missing.** Every run succeeded on its first attempt. Historical responses were not reused. The scientific worker, run command, infrastructure, configurations, dependencies and historical files were left unchanged. N=512 and optimization were not started.

The total-order ranking is **delta > sampling_sigma > log10_smoothing** for every response in both scenarios and every complete prefix. Precision is less secure than this qualitative ordering: dominant-factor intervals remain wide, several last-prefix changes exceed the preferred threshold, and every N=256 S2 interval contains zero.

## Methodology

The committed configurations are [gentle_fold](../../configs/sobol_gentle_fold_smoothing_v2.json) and [tight_fold](../../configs/sobol_tight_fold_smoothing_v2.json). SALib 1.5.1 sample.sobol.sample used N=256, D=3, second order enabled, scrambling enabled, design seed=123 and skip_values=0. The cost is N(2D+2)=256*8=2,048 per scenario. SALib analyze.sobol.analyze used 1,000 bootstrap resamples, confidence level=0.95 and analysis seed=123.

| Factor order | Independent design-space distribution | Physical meaning |
| --- | --- | --- |
| delta | Uniform [150, 300] | Regular XY spacing; observation count also changes |
| sampling_sigma | Uniform [0, 0.40] | Displacement standard deviation = sampling_sigma * delta |
| log10_smoothing | Uniform [2, 3.5] | smoothing=10**log10_smoothing; log-uniform on [100,3162.2776601683795] |

RBF, thin_plate_spline, epsilon=None, neighbors=None, sampling seed=0, extent 0-1000 on all axes, grid 50x50x50, interface tolerance=10, ordering, ground truth and metrics were preserved. XY perturbations use existing reflection into bounds and analytical Z recomputation; no vertical measurement noise is introduced.

The existing prepare -> run_local --resume -> merge_results -> analyze_results commands were used. run_local calls the unchanged run_single_case implementation. Each run wrote an independent JSON. Frozen identities, hashes, hybrid blocks and empty initial result directories were checked before execution; every saved result was then validated against its frozen design. No shared CSV was written during model execution.

The shared design SHA-256 is f0046993e2421404c5853c5a0048710b5df7a5cbeb7f16b51358835d2bdbc64a. Experiment fingerprints differ as required. Full hashes and execution evidence are in the comparison directory.

## S1/ST estimates and confidence intervals

S1 is a first-order variance contribution; ST includes all interactions involving a factor; S2 is a pairwise contribution after main effects are removed. All estimates are raw, without maximum normalization or clipping. Every +/- value is a **95% bootstrap confidence half-width**; interval endpoints are estimate +/- that value and the full width is twice it. Tables round to eight decimal places; CSVs retain full float precision. d=delta, s=sampling_sigma, l=log10_smoothing.

### gentle_fold

| Response | Factor | S1 +/- conf | ST +/- conf | ST-S1 | S1 rank | ST rank |
| --- | --- | --- | --- | --- | --- | --- |
| interface_match | d | 0.97621890 +/- 0.14242693 | 0.99954416 +/- 0.12404925 | 0.02332526 | 1 | 1 |
| interface_match | s | -0.00079235 +/- 0.02391161 | 0.01747439 +/- 0.00682197 | 0.01826674 | 3 | 2 |
| interface_match | l | -0.00051921 +/- 0.00356639 | 0.00036848 +/- 0.00011196 | 0.00088769 | 2 | 3 |
| lithology_match | d | 0.98964905 +/- 0.15167554 | 0.99829518 +/- 0.12477479 | 0.00864613 | 1 | 1 |
| lithology_match | s | 0.00585953 +/- 0.01951532 | 0.01358989 +/- 0.00410749 | 0.00773036 | 2 | 2 |
| lithology_match | l | 0.00121244 +/- 0.00466879 | 0.00071210 +/- 0.00016844 | -0.00050034 | 3 | 3 |
| mean_mae | d | 1.00425568 +/- 0.17271734 | 1.01337909 +/- 0.13061023 | 0.00912341 | 1 | 1 |
| mean_mae | s | -0.00073637 +/- 0.01798540 | 0.01479395 +/- 0.00613980 | 0.01553032 | 3 | 2 |
| mean_mae | l | -0.00024549 +/- 0.00254603 | 0.00021056 +/- 0.00007314 | 0.00045606 | 2 | 3 |
| mean_rmse | d | 1.00276899 +/- 0.17889747 | 1.01184651 +/- 0.13031859 | 0.00907753 | 1 | 1 |
| mean_rmse | s | -0.00041818 +/- 0.01771980 | 0.01399189 +/- 0.00570641 | 0.01441007 | 3 | 2 |
| mean_rmse | l | 0.00009174 +/- 0.00177818 | 0.00012549 +/- 0.00005641 | 0.00003375 | 2 | 3 |

### tight_fold

| Response | Factor | S1 +/- conf | ST +/- conf | ST-S1 | S1 rank | ST rank |
| --- | --- | --- | --- | --- | --- | --- |
| interface_match | d | 0.95111042 +/- 0.19120720 | 0.97312234 +/- 0.12977201 | 0.02201192 | 1 | 1 |
| interface_match | s | 0.02222240 +/- 0.02851380 | 0.02581957 +/- 0.00575222 | 0.00359718 | 2 | 2 |
| interface_match | l | 0.00304147 +/- 0.01335589 | 0.00629914 +/- 0.00197363 | 0.00325766 | 3 | 3 |
| lithology_match | d | 0.95205561 +/- 0.13820231 | 0.96924859 +/- 0.13011459 | 0.01719297 | 1 | 1 |
| lithology_match | s | 0.01849024 +/- 0.03189761 | 0.03841710 +/- 0.01052122 | 0.01992686 | 2 | 2 |
| lithology_match | l | 0.00090350 +/- 0.00579510 | 0.00109461 +/- 0.00027209 | 0.00019110 | 3 | 3 |
| mean_mae | d | 0.94989104 +/- 0.13800108 | 0.96625443 +/- 0.13029183 | 0.01636339 | 1 | 1 |
| mean_mae | s | 0.01681612 +/- 0.03207790 | 0.04042080 +/- 0.01066600 | 0.02360468 | 2 | 2 |
| mean_mae | l | 0.00095534 +/- 0.00511868 | 0.00085249 +/- 0.00022484 | -0.00010285 | 3 | 3 |
| mean_rmse | d | 0.96794847 +/- 0.14703848 | 0.97976621 +/- 0.12951886 | 0.01181774 | 1 | 1 |
| mean_rmse | s | 0.00659737 +/- 0.02432954 | 0.02718657 +/- 0.00846072 | 0.02058920 | 2 | 2 |
| mean_rmse | l | 0.00044112 +/- 0.00361945 | 0.00045701 +/- 0.00012901 | 0.00001589 | 3 | 3 |

ST reproduces d>s>l throughout. S1 instead gives d>l>s for gentle-fold interface match, RMSE and MAE; gentle-fold lithology and every tight-fold response give d>s>l. The gentle reversals concern tiny estimates whose intervals include zero, so they do not establish a scientifically meaningful reversal of the weak factors.

## Pairwise S2

**Every N=256 S2 interval contains zero. No pair receives a strong scientific interpretation.** Negative estimates are retained as finite-sample uncertainty, not interpreted as negative physical variance.

### gentle_fold

| Response | Pair | S2 +/- conf | Lower endpoint | Upper endpoint |
| --- | --- | --- | --- | --- |
| interface_match | d x s | 0.00303243 +/- 0.14304716 | -0.14001473 | 0.14607960 |
| interface_match | d x l | -0.01559264 +/- 0.13981059 | -0.15540323 | 0.12421795 |
| interface_match | s x l | -0.01260397 +/- 0.03254466 | -0.04514863 | 0.01994068 |
| lithology_match | d x s | -0.01245470 +/- 0.19406893 | -0.20652363 | 0.18161423 |
| lithology_match | d x l | -0.02762373 +/- 0.18837212 | -0.21599585 | 0.16074839 |
| lithology_match | s x l | -0.01530779 +/- 0.03283561 | -0.04814341 | 0.01752782 |
| mean_rmse | d x s | -0.00594300 +/- 0.26919080 | -0.27513380 | 0.26324780 |
| mean_rmse | d x l | -0.03028304 +/- 0.25814364 | -0.28842668 | 0.22786059 |
| mean_rmse | s x l | -0.01231161 +/- 0.02969631 | -0.04200792 | 0.01738470 |
| mean_mae | d x s | -0.00406545 +/- 0.25712554 | -0.26119099 | 0.25306009 |
| mean_mae | d x l | -0.02881649 +/- 0.24550791 | -0.27432440 | 0.21669141 |
| mean_mae | s x l | -0.00953520 +/- 0.02975780 | -0.03929300 | 0.02022260 |

### tight_fold

| Response | Pair | S2 +/- conf | Lower endpoint | Upper endpoint |
| --- | --- | --- | --- | --- |
| interface_match | d x s | -0.01684107 +/- 0.29634971 | -0.31319079 | 0.27950864 |
| interface_match | d x l | -0.01760133 +/- 0.29585560 | -0.31345693 | 0.27825427 |
| interface_match | s x l | -0.02766590 +/- 0.04293446 | -0.07060037 | 0.01526856 |
| lithology_match | d x s | 0.00453636 +/- 0.15500880 | -0.15047244 | 0.15954516 |
| lithology_match | d x l | -0.01868129 +/- 0.14227979 | -0.16096109 | 0.12359850 |
| lithology_match | s x l | -0.00777027 +/- 0.05514664 | -0.06291692 | 0.04737637 |
| mean_rmse | d x s | 0.00465179 +/- 0.18841107 | -0.18375928 | 0.19306286 |
| mean_rmse | d x l | -0.02401308 +/- 0.17508259 | -0.19909567 | 0.15106950 |
| mean_rmse | s x l | -0.00331363 +/- 0.04253237 | -0.04584600 | 0.03921874 |
| mean_mae | d x s | 0.00757810 +/- 0.15895110 | -0.15137301 | 0.16652920 |
| mean_mae | d x l | -0.02092599 +/- 0.14534224 | -0.16626823 | 0.12441624 |
| mean_mae | s x l | -0.00533989 +/- 0.05522870 | -0.06056859 | 0.04988881 |

For tight-fold d x s, the interface estimate is -0.01684107 +/- 0.29634971. Lithology, RMSE and MAE estimates are 0.00453636 +/- 0.15500880, 0.00465179 +/- 0.18841107 and 0.00757810 +/- 0.15895110. The latter are the largest positive pair estimates in those responses, but these intervals prevent establishing d x s as an important pair. Low total sampling_sigma influence also argues against a large interaction variance involving it.

## Complete-prefix convergence

Only the first 8*64, 8*128 and 8*256 saved rows were used, after validating the complete experiments. No new designs or model evaluations were generated for prefix analysis. Nested estimates are correlated.

The Phase 7B preferred criteria are absolute S1/ST change <0.03 from N=128 to N=256 for influential factors and 95% confidence half-width <0.05. These supersede the looser targets in the unchanged Phase 7A planning document for this assessment. They are study criteria, not universal guarantees. S2 needs sufficiently narrow uncertainty for strong interpretation.

### gentle_fold: every factor and prefix

| Response | Factor | Index | N64 +/- conf | N128 +/- conf | N256 +/- conf | Absolute last change |
| --- | --- | --- | --- | --- | --- | --- |
| interface_match | d | S1 | 1.04713327 +/- 0.27343464 | 1.00660499 +/- 0.20411540 | 0.97621890 +/- 0.14242693 | 0.03038609 |
| interface_match | d | ST | 1.03932417 +/- 0.25535120 | 1.02679739 +/- 0.17747421 | 0.99954416 +/- 0.12404925 | 0.02725324 |
| interface_match | s | S1 | -0.00133087 +/- 0.04209597 | -0.01232361 +/- 0.03975249 | -0.00079235 +/- 0.02391161 | 0.01153125 |
| interface_match | s | ST | 0.01504324 +/- 0.01123920 | 0.02054968 +/- 0.01102371 | 0.01747439 +/- 0.00682197 | 0.00307529 |
| interface_match | l | S1 | 0.00190306 +/- 0.00614450 | 0.00213357 +/- 0.00452267 | -0.00051921 +/- 0.00356639 | 0.00265278 |
| interface_match | l | ST | 0.00036411 +/- 0.00023653 | 0.00034730 +/- 0.00016326 | 0.00036848 +/- 0.00011196 | 0.00002117 |
| lithology_match | d | S1 | 1.06669336 +/- 0.29586795 | 1.05175691 +/- 0.22102138 | 0.98964905 +/- 0.15167554 | 0.06210787 |
| lithology_match | d | ST | 1.02522011 +/- 0.26169161 | 1.05798229 +/- 0.17822118 | 0.99829518 +/- 0.12477479 | 0.05968711 |
| lithology_match | s | S1 | 0.01097409 +/- 0.02962590 | 0.00207790 +/- 0.02895182 | 0.00585953 +/- 0.01951532 | 0.00378163 |
| lithology_match | s | ST | 0.00938747 +/- 0.00539457 | 0.01279267 +/- 0.00473422 | 0.01358989 +/- 0.00410749 | 0.00079722 |
| lithology_match | l | S1 | -0.00298302 +/- 0.00833447 | 0.00207073 +/- 0.00601489 | 0.00121244 +/- 0.00466879 | 0.00085829 |
| lithology_match | l | ST | 0.00069587 +/- 0.00035961 | 0.00066716 +/- 0.00023456 | 0.00071210 +/- 0.00016844 | 0.00004494 |
| mean_rmse | d | S1 | 1.02449395 +/- 0.34363360 | 1.07811577 +/- 0.26206848 | 1.00276899 +/- 0.17889747 | 0.07534678 |
| mean_rmse | d | ST | 0.99430049 +/- 0.28048779 | 1.07624821 +/- 0.18733847 | 1.01184651 +/- 0.13031859 | 0.06440169 |
| mean_rmse | s | S1 | 0.00767169 +/- 0.02717986 | -0.00096924 +/- 0.02425243 | -0.00041818 +/- 0.01771980 | 0.00055106 |
| mean_rmse | s | ST | 0.00752317 +/- 0.00517743 | 0.01056247 +/- 0.00464022 | 0.01399189 +/- 0.00570641 | 0.00342942 |
| mean_rmse | l | S1 | 0.00155552 +/- 0.00282922 | 0.00076718 +/- 0.00219123 | 0.00009174 +/- 0.00177818 | 0.00067544 |
| mean_rmse | l | ST | 0.00009355 +/- 0.00008224 | 0.00009711 +/- 0.00005377 | 0.00012549 +/- 0.00005641 | 0.00002838 |
| mean_mae | d | S1 | 1.04487226 +/- 0.33635773 | 1.07923420 +/- 0.25523894 | 1.00425568 +/- 0.17271734 | 0.07497852 |
| mean_mae | d | ST | 1.01439402 +/- 0.27740959 | 1.08107978 +/- 0.18749275 | 1.01337909 +/- 0.13061023 | 0.06770069 |
| mean_mae | s | S1 | 0.00478172 +/- 0.02372263 | -0.00507121 +/- 0.02479108 | -0.00073637 +/- 0.01798540 | 0.00433484 |
| mean_mae | s | ST | 0.00710567 +/- 0.00440675 | 0.01164970 +/- 0.00567809 | 0.01479395 +/- 0.00613980 | 0.00314425 |
| mean_mae | l | S1 | 0.00149791 +/- 0.00377112 | 0.00078005 +/- 0.00291884 | -0.00024549 +/- 0.00254603 | 0.00102555 |
| mean_mae | l | ST | 0.00018435 +/- 0.00013836 | 0.00019323 +/- 0.00010452 | 0.00021056 +/- 0.00007314 | 0.00001734 |

### gentle_fold: every pair and prefix

| Response | Pair | N64 +/- conf | N128 +/- conf | N256 +/- conf | Absolute last change |
| --- | --- | --- | --- | --- | --- |
| interface_match | d x s | -0.07470410 +/- 0.27506469 | -0.01109125 +/- 0.21481348 | 0.00303243 +/- 0.14304716 | 0.01412368 |
| interface_match | d x l | -0.07665966 +/- 0.28223832 | -0.04252446 +/- 0.20869908 | -0.01559264 +/- 0.13981059 | 0.02693182 |
| interface_match | s x l | -0.00366311 +/- 0.05872229 | -0.00243749 +/- 0.05215292 | -0.01260397 +/- 0.03254466 | 0.01016648 |
| lithology_match | d x s | -0.11505579 +/- 0.38553287 | -0.04106933 +/- 0.29848903 | -0.01245470 +/- 0.19406893 | 0.02861463 |
| lithology_match | d x l | -0.10781048 +/- 0.39191925 | -0.05654197 +/- 0.29295400 | -0.02762373 +/- 0.18837212 | 0.02891824 |
| lithology_match | s x l | -0.01309889 +/- 0.05022134 | -0.02184427 +/- 0.04439983 | -0.01530779 +/- 0.03283561 | 0.00653648 |
| mean_rmse | d x s | -0.11067023 +/- 0.52213369 | -0.03839505 +/- 0.41089336 | -0.00594300 +/- 0.26919080 | 0.03245205 |
| mean_rmse | d x l | -0.10841331 +/- 0.52546749 | -0.05715066 +/- 0.39965118 | -0.03028304 +/- 0.25814364 | 0.02686761 |
| mean_rmse | s x l | -0.02399932 +/- 0.03934866 | -0.01424335 +/- 0.03808502 | -0.01231161 +/- 0.02969631 | 0.00193174 |
| mean_mae | d x s | -0.11466898 +/- 0.49345170 | -0.03619103 +/- 0.38975611 | -0.00406545 +/- 0.25712554 | 0.03212557 |
| mean_mae | d x l | -0.10701369 +/- 0.50304510 | -0.05671664 +/- 0.37968775 | -0.02881649 +/- 0.24550791 | 0.02790015 |
| mean_mae | s x l | -0.01532118 +/- 0.03877201 | -0.00836369 +/- 0.03946176 | -0.00953520 +/- 0.02975780 | 0.00117151 |

### tight_fold: every factor and prefix

| Response | Factor | Index | N64 +/- conf | N128 +/- conf | N256 +/- conf | Absolute last change |
| --- | --- | --- | --- | --- | --- | --- |
| interface_match | d | S1 | 0.99981008 +/- 0.36928441 | 0.90192957 +/- 0.24306202 | 0.95111042 +/- 0.19120720 | 0.04918085 |
| interface_match | d | ST | 1.01968004 +/- 0.29188841 | 0.92561211 +/- 0.19141091 | 0.97312234 +/- 0.12977201 | 0.04751023 |
| interface_match | s | S1 | 0.07862089 +/- 0.06789177 | 0.02826084 +/- 0.04290177 | 0.02222240 +/- 0.02851380 | 0.00603844 |
| interface_match | s | ST | 0.03096267 +/- 0.01238709 | 0.02696849 +/- 0.00830243 | 0.02581957 +/- 0.00575222 | 0.00114892 |
| interface_match | l | S1 | -0.02577347 +/- 0.02574042 | -0.00341210 +/- 0.02078124 | 0.00304147 +/- 0.01335589 | 0.00645357 |
| interface_match | l | ST | 0.00825642 +/- 0.00477001 | 0.00648683 +/- 0.00271718 | 0.00629914 +/- 0.00197363 | 0.00018769 |
| lithology_match | d | S1 | 1.01549611 +/- 0.29317926 | 0.95712252 +/- 0.19871038 | 0.95205561 +/- 0.13820231 | 0.00506690 |
| lithology_match | d | ST | 0.98031106 +/- 0.27108300 | 0.96482963 +/- 0.18159131 | 0.96924859 +/- 0.13011459 | 0.00441896 |
| lithology_match | s | S1 | 0.02158391 +/- 0.05679766 | 0.01940815 +/- 0.04597617 | 0.01849024 +/- 0.03189761 | 0.00091791 |
| lithology_match | s | ST | 0.02936240 +/- 0.01711278 | 0.03640642 +/- 0.01409135 | 0.03841710 +/- 0.01052122 | 0.00201069 |
| lithology_match | l | S1 | -0.00943020 +/- 0.01172886 | 0.00043986 +/- 0.00847383 | 0.00090350 +/- 0.00579510 | 0.00046364 |
| lithology_match | l | ST | 0.00111695 +/- 0.00054970 | 0.00115414 +/- 0.00041765 | 0.00109461 +/- 0.00027209 | 0.00005953 |
| mean_rmse | d | S1 | 1.02421773 +/- 0.30085841 | 0.99375366 +/- 0.20537049 | 0.96794847 +/- 0.14703848 | 0.02580519 |
| mean_rmse | d | ST | 0.98010423 +/- 0.26821651 | 0.99545533 +/- 0.18758946 | 0.97976621 +/- 0.12951886 | 0.01568912 |
| mean_rmse | s | S1 | 0.03052650 +/- 0.04590496 | 0.00843668 +/- 0.03345329 | 0.00659737 +/- 0.02432954 | 0.00183931 |
| mean_rmse | s | ST | 0.02004310 +/- 0.01177099 | 0.02293499 +/- 0.00943263 | 0.02718657 +/- 0.00846072 | 0.00425158 |
| mean_rmse | l | S1 | -0.00654359 +/- 0.00723651 | 0.00042366 +/- 0.00557420 | 0.00044112 +/- 0.00361945 | 0.00001746 |
| mean_rmse | l | ST | 0.00046735 +/- 0.00029043 | 0.00048110 +/- 0.00020422 | 0.00045701 +/- 0.00012901 | 0.00002409 |
| mean_mae | d | S1 | 1.01479896 +/- 0.29117439 | 0.96267387 +/- 0.19587750 | 0.94989104 +/- 0.13800108 | 0.01278283 |
| mean_mae | d | ST | 0.98215299 +/- 0.26751857 | 0.97087391 +/- 0.18280288 | 0.96625443 +/- 0.13029183 | 0.00461949 |
| mean_mae | s | S1 | 0.02454107 +/- 0.05737624 | 0.01678290 +/- 0.04518113 | 0.01681612 +/- 0.03207790 | 0.00003321 |
| mean_mae | s | ST | 0.03098050 +/- 0.01869927 | 0.03746636 +/- 0.01432828 | 0.04042080 +/- 0.01066600 | 0.00295444 |
| mean_mae | l | S1 | -0.00780712 +/- 0.01044779 | 0.00042829 +/- 0.00748591 | 0.00095534 +/- 0.00511868 | 0.00052706 |
| mean_mae | l | ST | 0.00087446 +/- 0.00048196 | 0.00087960 +/- 0.00034322 | 0.00085249 +/- 0.00022484 | 0.00002711 |

### tight_fold: every pair and prefix

| Response | Pair | N64 +/- conf | N128 +/- conf | N256 +/- conf | Absolute last change |
| --- | --- | --- | --- | --- | --- |
| interface_match | d x s | -0.13266815 +/- 0.52483476 | -0.02222178 +/- 0.38293283 | -0.01684107 +/- 0.29634971 | 0.00538071 |
| interface_match | d x l | -0.05401948 +/- 0.52793887 | -0.00958136 +/- 0.38778509 | -0.01760133 +/- 0.29585560 | 0.00801997 |
| interface_match | s x l | -0.12972271 +/- 0.10146729 | -0.04712471 +/- 0.06303945 | -0.02766590 +/- 0.04293446 | 0.01945881 |
| lithology_match | d x s | -0.07734943 +/- 0.27408055 | -0.01825250 +/- 0.18879067 | 0.00453636 +/- 0.15500880 | 0.02278887 |
| lithology_match | d x l | -0.06883055 +/- 0.26383954 | -0.03763925 +/- 0.18203338 | -0.01868129 +/- 0.14227979 | 0.01895796 |
| lithology_match | s x l | -0.00202839 +/- 0.09542425 | -0.01231509 +/- 0.07917945 | -0.00777027 +/- 0.05514664 | 0.00454482 |
| mean_rmse | d x s | -0.10764539 +/- 0.37168410 | -0.02059976 +/- 0.26957223 | 0.00465179 +/- 0.18841107 | 0.02525155 |
| mean_rmse | d x l | -0.08863263 +/- 0.36561913 | -0.04317551 +/- 0.26177076 | -0.02401308 +/- 0.17508259 | 0.01916243 |
| mean_rmse | s x l | -0.02380371 +/- 0.07741339 | -0.01067814 +/- 0.05605482 | -0.00331363 +/- 0.04253237 | 0.00736451 |
| mean_mae | d x s | -0.08742743 +/- 0.29513981 | -0.01453307 +/- 0.20298676 | 0.00757810 +/- 0.15895110 | 0.02211117 |
| mean_mae | d x l | -0.07852969 +/- 0.28581000 | -0.03848710 +/- 0.19601502 | -0.02092599 +/- 0.14534224 | 0.01756110 |
| mean_mae | s x l | -0.01107878 +/- 0.09249833 | -0.01069548 +/- 0.07639368 | -0.00533989 +/- 0.05522870 | 0.00535559 |

### Ranking stability

| Scenario | Response | S1 N64 | S1 N128 | S1 N256 | ST at all N |
| --- | --- | --- | --- | --- | --- |
| gentle_fold | interface_match | d > l > s | d > l > s | d > l > s | d > s > l |
| gentle_fold | lithology_match | d > s > l | d > s > l | d > s > l | d > s > l |
| gentle_fold | mean_rmse | d > s > l | d > l > s | d > l > s | d > s > l |
| gentle_fold | mean_mae | d > s > l | d > l > s | d > l > s | d > s > l |
| tight_fold | interface_match | d > s > l | d > s > l | d > s > l | d > s > l |
| tight_fold | lithology_match | d > s > l | d > s > l | d > s > l | d > s > l |
| tight_fold | mean_rmse | d > s > l | d > s > l | d > s > l | d > s > l |
| tight_fold | mean_mae | d > s > l | d > s > l | d > s > l | d > s > l |

All ST rankings are unchanged. Delta is first in S1 at every prefix. Weak S1 orderings can change around zero; those ranks are not statistically resolved.

### Classification

The response classification concerns numerical S1/ST precision separately from the stable ranking. Stable point estimates with wide intervals are borderline. Gentle/interface is also borderline because its S1 change exceeds 0.03 by only 0.000386. Material last-prefix drift with wide intervals is insufficiently stable. None meets every influential-factor precision target.

| Scenario | Response | Max S1/ST last change | Delta S1 half-width | Delta ST half-width | Classification |
| --- | --- | --- | --- | --- | --- |
| gentle_fold | interface_match | 0.03038609 | 0.14242693 | 0.12404925 | borderline |
| gentle_fold | lithology_match | 0.06210787 | 0.15167554 | 0.12477479 | insufficiently stable |
| gentle_fold | mean_rmse | 0.07534678 | 0.17889747 | 0.13031859 | insufficiently stable |
| gentle_fold | mean_mae | 0.07497852 | 0.17271734 | 0.13061023 | insufficiently stable |
| tight_fold | interface_match | 0.04918085 | 0.19120720 | 0.12977201 | insufficiently stable |
| tight_fold | lithology_match | 0.00506690 | 0.13820231 | 0.13011459 | borderline |
| tight_fold | mean_rmse | 0.02580519 | 0.14703848 | 0.12951886 | borderline |
| tight_fold | mean_mae | 0.01278283 | 0.13800108 | 0.13029183 | borderline |

At parameter level, sampling_sigma and log10_smoothing pass both last-prefix change and half-width targets for every response: converged/stable enough for their small-effect magnitudes, without resolving tiny S1 ranks or proving exactly zero main effects. Delta causes the response-level precision limitation. Direct delta-containing S2 estimates are insufficiently stable for pair attribution; sigma-smoothing S2 estimates are borderline around zero. Full factor/pair classifications, interval endpoints and full widths are in the linked comparison CSVs.

## Morris versus Sobol interpretation

The revised Morris ordering d>s>l agrees with ST in all eight scenario-response combinations. Sobol adds a scale distinction: delta accounts for almost all estimated variance; sampling_sigma is clearly second but has a small total variance contribution. Morris mu_star measures elementary-effect magnitude, not variance fraction, and must not be numerically equated to S1/ST or normalized in the same way.

ST-S1 point estimates suggest small interaction participation by delta and sampling_sigma. Sampling_sigma gaps are 0.00773036-0.01826674 in gentle_fold and 0.00359718-0.02360469 in tight_fold. Tight-fold lithology/RMSE/MAE gaps are about 0.0199/0.0206/0.0236. These are small fractions of total response variance. Marginal intervals cannot be subtracted to obtain a valid gap interval, and direct S2 uncertainty prevents confident attribution to a specific pair.

Smoothing remains very weak in total influence, including all its interactions. The largest smoothing ST is 0.00629914 for tight-fold interface match, with upper bootstrap endpoint 0.00827277; all other smoothing ST upper endpoints are smaller. This supports practically negligible smoothing influence in this box, not exact mathematical irrelevance or a conclusion outside the declared range.

The small signed Morris mu for tight-fold sampling_sigma remains compatible with sign-changing nonlinear effects and/or interactions. S1 can capture a nonmonotonic main effect even when signed elementary effects cancel. Sobol indices contain no effect direction: retain Morris mu for direction. The comparison CSV records saved Morris mu, mu_star, sigma and rank alongside Sobol indices and ranks; no Morris experiment was rerun.

## Gentle versus tight folds

Both scenarios share the identical ordered design and sample counts at every run. Tight_fold has worse quality and much larger absolute error variability, while the broad ordering persists. Its amplitude and wavelength both differ, so this comparison does not isolate either geological property independently.

| Scenario | Response | Minimum | Mean | Maximum | Sample standard deviation |
| --- | --- | --- | --- | --- | --- |
| gentle_fold | interface_match | 57.38000000 | 83.17154297 | 99.62000000 | 12.54650817 |
| gentle_fold | lithology_match | 96.17120000 | 98.65215664 | 99.78880000 | 0.96386843 |
| gentle_fold | mean_rmse | 6.05101014 | 12.89441754 | 36.29123976 | 7.49188231 |
| gentle_fold | mean_mae | 5.39666858 | 8.99784756 | 20.94481890 | 3.84298707 |
| tight_fold | interface_match | 4.40000000 | 25.46071289 | 85.32000000 | 18.08368058 |
| tight_fold | lithology_match | 82.12800000 | 91.03145898 | 98.80560000 | 4.69523357 |
| tight_fold | mean_rmse | 9.03811308 | 60.76651650 | 142.48565765 | 34.65092679 |
| tight_fold | mean_mae | 6.38358778 | 45.12916660 | 90.66672690 | 24.81774957 |

Sampling_sigma ST is 0.01358989-0.01747439 for gentle_fold and 0.02581958-0.04042080 for tight_fold. Secondary sampling influence is larger in the difficult scenario, but remains small beside delta. Smoothing is also relatively larger in tight_fold yet small in absolute variance contribution. These observations are conditional on the stated scenarios and distributions.

## Recommendation about N=512

**N=512 is scientifically justified and recommended for both scenarios before precise final variance attribution or interaction refinement. It is not necessary solely to confirm the robust ST ordering or low smoothing influence.**

Reasons are the gentle-fold lithology/RMSE/MAE last-prefix drift, drift of the primary tight-fold interface response, dominant-factor intervals above the preferred precision for every response, and unresolved direct S2 estimates. Gentle/interface is close to the change target but still has wide intervals; tight-fold supporting responses have more stable points but broad dominant-factor uncertainty.

Doubling N is not guaranteed to meet a 0.05 half-width or resolve small S2 effects. Even a heuristic 1/sqrt(N) width reduction would leave many intervals above the target; quasi-Monte Carlo behavior does not guarantee that scaling. An extension is a refinement step requiring reassessment and separate approval, not an automatic convergence fix. No N=512 design was prepared, imported or executed.

## Numerical behavior and limitations

- Some delta S1/ST estimates slightly exceed one, especially gentle-fold RMSE/MAE. Several S1/S2 estimates are negative. All are retained; these finite-sample values within uncertainty are not automatically software errors or negative physical variance.
- Some near-zero ST-S1 gaps are slightly negative (gentle lithology smoothing, tight MAE smoothing). They are estimator artifacts, not negative interaction variance.
- Every direct S2 interval contains zero. This does not prove exactly zero population interaction. Low smoothing ST is more informative about its practical interaction importance than noisy direct pair estimates.
- Seed=0 conditions results on one spatial perturbation realization. Random seeds, observation noise and field uncertainty are not marginalized over.
- Delta changes observation count discretely. This design contains 16, 25, 36 and 49 XY positions per interface. Grid-count changes and changed assignment of fixed-seed draws create nonsmooth responses.
- Tight_fold at delta=300 and sampling_sigma=0 has documented aliasing. The exact corner is not sampled by the scrambled continuous design, but nearby poorly sampled states matter. Do not attribute this solely to smoothing.
- Bootstrap intervals do not quantify every source of quasi-Monte Carlo integration error. Prefixes are correlated and marginal intervals are not simultaneous confidence statements.
- Uniform design-space weighting is not a field-derived or acquisition-cost distribution. Conclusions apply to these bounds, kernel, scenarios, metrics, grid and tolerance.
- Execution was local through the HPC-compatible worker. Existing environment metadata inconsistencies were recorded by preflight and left unchanged.

## Runtime and generated outputs

| Scenario | Success / expected | Failed | Missing | Worker seconds | Runner wall seconds |
| --- | --- | --- | --- | --- | --- |
| gentle_fold | 2048 / 2048 | 0 | 0 | 1563.61992670 | 1796.93387380 |
| tight_fold | 2048 / 2048 | 0 | 0 | 1524.90137830 | 1732.64426790 |

Combined worker time is 3088.521305 seconds; sum of runner wall times is 3529.578142 seconds; first-runner-start to last-runner-finish campaign wall time is 3561.649728 seconds, including the inter-scenario gap. Preparation, merge, analysis and tests are outside that campaign timing scope. Definitions and per-scenario timestamp windows are in runtime_summary.json.

Each production directory contains frozen configuration/design/manifest, preflight, 2,048 independent JSONs, execution validation/timing/logs, merged/runs.csv, eight standard report files and sixteen PNGs. Standard reports are sobol_indices.csv, sobol_interactions.csv, sobol_rankings.csv, sobol_convergence.csv, response_summary.csv, best_worst_runs.csv, execution_summary.json and summary.txt.

The [comparison directory](../../results/scientific_validation/sobol_n256_comparison) contains [convergence_decision.json](../../results/scientific_validation/sobol_n256_comparison/convergence_decision.json), full [prefix diagnostics](../../results/scientific_validation/sobol_n256_comparison/prefix_diagnostics.csv) with interval endpoints/full widths, factor/pair assessments, rank stability, Morris comparison, runtime and validation evidence. Its report-only build_comparison.py reads saved CSVs and never generates designs, estimates indices or calls models. It is not part of the pipeline infrastructure.

## Representative standard figures

All figures use the existing headless Agg implementation. Each response has S1/ST bars with intervals, signed S2 visualization, ST-S1 participation and prefix convergence.

![Tight-fold interface S1/ST](../../results/pipeline/sobol_tight_fold_smoothing_v2/figures/sobol/interface_match/s1_st.png)

![Tight-fold interface S2](../../results/pipeline/sobol_tight_fold_smoothing_v2/figures/sobol/interface_match/s2_interactions.png)

![Gentle-fold interface convergence](../../results/pipeline/sobol_gentle_fold_smoothing_v2/figures/sobol/interface_match/convergence.png)

Plots retain raw intervals and signed estimates. Exact numerical convergence tables remain useful where tiny effects are hard to see on the common scale.

## Final verification

The full thesis_AHS suite passed before execution (**268 tests**, 243.23 seconds) and after analysis (**268 tests**, 103.51 seconds), with the same 39 known warnings. Historical Morris numerical regressions passed. SHA-256 comparison of all **1,049 pre-existing files** found zero changes and zero deletions, including evaluate_case/model.py, run_single_case.py, infrastructure, configurations, historical results, fixtures, both final Morris scripts and the Sobol planning document. Two unrelated source files already dirty before this phase were also unchanged relative to the initial snapshot.

Production resume checks for run 17 in each scenario returned skipped/success, with identical result-file hashes and zero model evaluations. Validation evidence is in [validation_manifest.json](../../results/scientific_validation/sobol_n256_comparison/validation_manifest.json) and [resume_validation.json](../../results/scientific_validation/sobol_n256_comparison/resume_validation.json). No commit, push, N=512 execution or optimization was performed.

## Descriptive sampling-count check

The following summaries use the existing 4,096 responses only. They help explain delta dominance; they do not isolate observation count from spacing, coverage or the other factors. Uniform delta weights these regimes by their interval lengths, rather than assigning equal weight to each observation count.

| Scenario | XY locations per interface | Design rows | Mean interface match | Mean RMSE |
| --- | --- | --- | --- | --- |
| gentle_fold | 16 | 684 | 67.15874269 | 21.31657787 |
| gentle_fold | 25 | 680 | 87.11726471 | 10.25443775 |
| gentle_fold | 36 | 456 | 93.60881579 | 7.55709150 |
| gentle_fold | 49 | 228 | 98.56745614 | 6.17621263 |
| tight_fold | 16 | 684 | 10.43701754 | 102.06413491 |
| tight_fold | 25 | 680 | 18.64694118 | 56.68514182 |
| tight_fold | 36 | 456 | 37.93377193 | 28.09288826 |
| tight_fold | 49 | 228 | 65.90745614 | 14.39343870 |

The unchanged sampling function uses arange at spacing delta and retains coordinates <=1000. Observation-count transitions therefore occur at delta=1000/6, 200 and 250 within this range. The four-level Morris delta design used 150, 200, 250 and 300, including exact transition values; the continuous Sobol design samples interiors. Consequently endpoint behavior and sampling-state weighting differ even under identical factor bounds. This helps explain why Morris elementary-effect magnitudes and Sobol variance shares need not have comparable secondary-factor prominence. It is not evidence that the scientific code changed. Full delta ranges and response means are in [sampling_count_response_summary.csv](../../results/scientific_validation/sobol_n256_comparison/sampling_count_response_summary.csv).

A complete generated-file inventory with SHA-256 hashes (excluding the inventory itself) is available as [output_inventory.csv](../../results/scientific_validation/sobol_n256_comparison/output_inventory.csv). Both production directories contain 2,081 files each: 2,048 run JSONs, frozen inputs, preflight and execution evidence, merged data, standard reports and figures.
