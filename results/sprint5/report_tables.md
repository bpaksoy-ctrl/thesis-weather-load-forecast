## Residual diagnostics

| Model | Period | Mean | SD | Skew | Excess kurtosis | Share of errors above 1 GW | Slope [95% CI] | Joint p | ACF lag 24 | ACF lag 168 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Validation | +151 | 657 | 0.51 | 2.61 | 13% | 1.06 [1.04, 1.09] | <.001 | 0.37 | 0.07 |
| XGBoost D | Before change | +181 | 707 | 0.83 | 2.61 | 13% | 1.02 [0.98, 1.05] | 0.003 | 0.48 | −0.01 |
| XGBoost D | After change | −546 | 919 | −0.85 | 0.34 | 27% | 0.81 [0.77, 0.85] | <.001 | 0.65 | 0.58 |
| SARIMAX D | Validation | +4 | 773 | −0.52 | 5.57 | 14% | 0.95 [0.92, 0.98] | 0.001 | 0.33 | −0.16 |
| SARIMAX D | Before change | +34 | 823 | 0.33 | 5.06 | 15% | 0.94 [0.90, 0.98] | 0.015 | 0.48 | −0.24 |
| SARIMAX D | After change | −25 | 564 | −0.11 | 8.58 | 6% | 0.94 [0.89, 0.99] | 0.047 | 0.33 | −0.02 |
| Polynomial LR D | Validation | +67 | 681 | 0.18 | 3.06 | 12% | 1.00 [0.97, 1.03] | 0.207 | 0.33 | 0.08 |
| Polynomial LR D | Before change | +319 | 695 | 0.73 | 2.49 | 14% | 1.05 [1.01, 1.09] | <.001 | 0.45 | 0.05 |
| Polynomial LR D | After change | −469 | 830 | −0.88 | 1.07 | 22% | 0.84 [0.79, 0.89] | <.001 | 0.57 | 0.47 |
| XGBoost C | Validation | +102 | 862 | 0.23 | 2.69 | 19% | 1.04 [1.01, 1.07] | 0.003 | 0.36 | 0.02 |
| XGBoost C | Before change | +30 | 864 | 0.38 | 3.57 | 17% | 0.99 [0.95, 1.03] | 0.864 | 0.40 | −0.10 |
| XGBoost C | After change | −197 | 625 | −0.56 | 3.53 | 11% | 0.99 [0.95, 1.03] | <.001 | 0.43 | 0.12 |
| Weekly naive | Validation | +23 | 1,083 | 0.18 | 5.62 | 22% | 0.86 [0.81, 0.91] | <.001 | 0.36 | −0.41 |
| Weekly naive | Before change | +8 | 1,190 | 0.26 | 5.09 | 23% | 0.81 [0.74, 0.88] | <.001 | 0.56 | −0.44 |
| Weekly naive | After change | −54 | 736 | −0.68 | 7.94 | 11% | 0.85 [0.77, 0.93] | 0.002 | 0.42 | −0.37 |

## Part of day

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| night 00-05 | 220 (+47) | 278 (+118) | 234 (+32) | 174 (+6) | 165 (+6) | 233 (+1) |
| morning 06-10 | 503 (+184) | 552 (+189) | 740 (−528) | 503 (+10) | 487 (+41) | 425 (−18) |
| midday 11-15 | 879 (+416) | 960 (+424) | 1,578 (−1,508) | 996 (+6) | 1,195 (+57) | 491 (−46) |
| evening 16-20 | 446 (+72) | 420 (+111) | 738 (−596) | 483 (−9) | 410 (+50) | 446 (−49) |
| late 21-23 | 276 (−8) | 291 (+7) | 301 (−49) | 261 (+8) | 251 (+16) | 328 (−11) |

## Day type

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| working day | 460 (+98) [241] | 491 (+158) [125] | 776 (−632) [116] | 475 (−29) [241] | 508 (+4) [125] | 345 (−80) [116] |
| day next to a holiday | 604 (+388) [12] | 951 (+520) [2] | 1,070 (−747) [8] | 498 (+350) [12] | 535 (+411) [2] | 384 (−47) [8] |
| Saturday | 396 (+165) [50] | 492 (+183) [26] | 556 (−342) [27] | 445 (−25) [50] | 483 (+28) [26] | 444 (+31) [27] |
| Sunday | 445 (+183) [43] | 450 (+97) [20] | 592 (−451) [23] | 512 (−20) [43] | 436 (+16) [20] | 327 (−37) [23] |
| public holiday | 976 (+866) [11] | 1,460 (+1,458) [3] | 780 (+5) [7] | 890 (+570) [11] | 1,212 (+1,204) [3] | 967 (+741) [7] |

## Holiday gaps

| Model | Period | Day type | Days | MAE | Bias | Gap to working days [95% CI] | Effect size d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Validation | public holiday | 11 | 976 | +866 | +516 [285, 847] | 2.31 |
| XGBoost D | Validation | day next to a holiday | 12 | 604 | +388 | +143 [48, 250] | 0.71 |
| XGBoost D | Before change | public holiday | 3 | 1,460 | +1,458 | +969 [406, 1,270] | 4.50 |
| XGBoost D | Before change | day next to a holiday | 2 | 951 | +520 | +460 [152, 772] | 2.27 |
| XGBoost D | After change | public holiday | 7 | 780 | +5 | +4 [−149, 166] | 0.01 |
| XGBoost D | After change | day next to a holiday | 8 | 1,070 | −747 | +294 [113, 516] | 0.92 |
| SARIMAX D | Validation | public holiday | 11 | 890 | +570 | +414 [110, 777] | 1.38 |
| SARIMAX D | Validation | day next to a holiday | 12 | 498 | +350 | +22 [−129, 182] | 0.08 |
| SARIMAX D | Before change | public holiday | 3 | 1,212 | +1,204 | +703 [−90, 1,123] | 2.45 |
| SARIMAX D | Before change | day next to a holiday | 2 | 535 | +411 | +27 [−318, 377] | 0.10 |
| SARIMAX D | After change | public holiday | 7 | 967 | +741 | +623 [228, 1,138] | 2.65 |
| SARIMAX D | After change | day next to a holiday | 8 | 384 | −47 | +40 [−91, 191] | 0.20 |

## Season

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| winter | 394 (−26) [90] | 506 (+89) [90] | n/a | 386 (+96) [90] | 487 (+117) [90] | n/a |
| spring | 539 (+191) [88] | 672 (+422) [29] | 840 (−647) [59] | 553 (−45) [88] | 759 (+39) [29] | 449 (−54) [59] |
| summer | 552 (+293) [92] | n/a | 674 (−527) [92] | 588 (−14) [92] | n/a | 311 (−16) [92] |
| autumn | 393 (+143) [87] | 429 (+204) [57] | 704 (−407) [30] | 425 (−21) [87] | 416 (−99) [57] | 473 (+5) [30] |

## Demand band

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| low demand | 575 (+470) | 570 (+484) | 367 (−31) | 530 (+191) | 481 (+283) | 323 (+141) |
| middle demand | 355 (+54) | 473 (+216) | 519 (−331) | 417 (−41) | 480 (+98) | 355 (+45) |
| high demand | 451 (−164) | 483 (−77) | 1,132 (−1,038) | 509 (−192) | 549 (−201) | 442 (−183) |

## Forecast band

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| low forecast | 496 (+281) | 405 (+239) | 831 (−694) | 557 (−96) | 408 (−102) | 293 (−99) |
| middle forecast | 486 (+129) | 557 (+166) | 802 (−627) | 456 (+53) | 585 (+67) | 379 (−53) |
| high forecast | 422 (+22) | 542 (+154) | 426 (−133) | 433 (+87) | 532 (+114) | 442 (+47) |

## Peak risk

| Model | Period | Hours selected by | Hours | MAE | Bias | Share under-forecast | Mean size when under | Share under by >1 GW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Validation | observed demand | 759 | 406 | −216 | 67% | 466 | 7% |
| XGBoost D | Validation | forecast | 749 | 413 | +66 | 49% | 354 | 1% |
| XGBoost D | Before change | observed demand | 441 | 428 | −211 | 65% | 493 | 7% |
| XGBoost D | Before change | forecast | 446 | 444 | +181 | 41% | 315 | 1% |
| XGBoost D | After change | observed demand | 36 | 905 | −881 | 89% | 1,005 | 33% |
| XGBoost D | After change | forecast | 11 | 176 | +41 | 27% | 245 | 0% |
| SARIMAX D | Validation | observed demand | 759 | 392 | −187 | 60% | 483 | 8% |
| SARIMAX D | Validation | forecast | 757 | 402 | +154 | 42% | 298 | 1% |
| SARIMAX D | Before change | observed demand | 441 | 485 | −233 | 68% | 526 | 9% |
| SARIMAX D | Before change | forecast | 424 | 480 | +214 | 45% | 297 | 0% |
| SARIMAX D | After change | observed demand | 36 | 847 | −816 | 94% | 880 | 33% |
| SARIMAX D | After change | forecast | 15 | 495 | +419 | 27% | 143 | 0% |
| XGBoost C | Validation | observed demand | 759 | 520 | −348 | 72% | 603 | 13% |
| XGBoost C | Validation | forecast | 702 | 462 | +90 | 51% | 365 | 2% |
| XGBoost C | Before change | observed demand | 441 | 564 | −372 | 70% | 670 | 15% |
| XGBoost C | Before change | forecast | 379 | 492 | +198 | 43% | 342 | 1% |
| XGBoost C | After change | observed demand | 36 | 1,135 | −1,133 | 97% | 1,165 | 53% |
| XGBoost C | After change | forecast | 5 | 115 | −67 | 60% | 143 | 0% |

## Daily peak

| Model | Period | Days | Peak MAE | Peak bias | Share of peaks under-forecast | Timing MAE (h) | Exact peak hour |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Validation | 357 | 310 | −21 | 54% | 0.63 | 69% |
| XGBoost D | Before change | 176 | 345 | +118 | 40% | 0.51 | 72% |
| XGBoost D | After change | 181 | 389 | −172 | 65% | 3.30 | 32% |
| SARIMAX D | Validation | 357 | 322 | −18 | 48% | 0.65 | 80% |
| SARIMAX D | Before change | 176 | 332 | +70 | 46% | 0.26 | 90% |
| SARIMAX D | After change | 181 | 433 | −123 | 61% | 3.28 | 43% |
| XGBoost C | Validation | 357 | 377 | −136 | 59% | 0.92 | 62% |
| XGBoost C | Before change | 176 | 348 | −16 | 56% | 0.35 | 81% |
| XGBoost C | After change | 181 | 504 | −348 | 77% | 3.54 | 24% |
| Weekly naive | Validation | 357 | 451 | +17 | 46% | 1.13 | 63% |
| Weekly naive | Before change | 176 | 550 | +9 | 54% | 0.45 | 79% |
| Weekly naive | After change | 181 | 558 | −44 | 52% | 3.83 | 33% |

## Temperature third

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| cold third | 345 (−36) | 453 (+58) | 519 (−251) | 324 (−34) | 471 (+34) | 349 (−40) |
| middle third | 425 (+115) | 524 (+259) | 634 (−342) | 445 (+36) | 523 (+46) | 429 (+18) |
| warm third | 625 (+351) | 724 (+481) | 797 (−667) | 678 (+6) | 639 (−18) | 365 (−43) |

## Sky

| Group | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| cloudy day | 385 (−64) [152] | 466 (+80) [143] | 527 (−232) [20] | 426 (−105) [152] | 473 (−93) [143] | 477 (−273) [20] |
| partly sunny day | 509 (+223) [86] | 689 (+620) [33] | 579 (−326) [56] | 562 (−13) [86] | 663 (+583) [33] | 364 (−6) [56] |
| sunny day | 552 (+373) [119] | n/a | 854 (−724) [105] | 516 (+156) [119] | n/a | 375 (+12) [105] |

## Extreme days

| Period | Condition | Days | XGBoost D | SARIMAX D | XGBoost C | XGBoost A |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | normal day | 348 | 472 / 680 (+154) | 487 / 774 (+13) | 599 / 872 (+104) | 616 / 923 (+167) |
| Validation | cold day | 2 | 324 / 523 (+139) | 383 / 704 (+258) | 383 / 669 (+232) | 480 / 664 (−74) |
| Validation | hot day | 7 | 404 / 499 (+18) | 599 / 728 (−529) | 616 / 779 (−20) | 692 / 968 (+158) |
| Before change | normal day | 168 | 505 / 729 (+193) | 507 / 822 (+28) | 574 / 853 (+29) | 598 / 873 (−29) |
| Before change | cold day | 8 | 577 / 777 (−63) | 542 / 864 (+161) | 709 / 1,094 (+41) | 779 / 1,055 (−249) |
| After change | normal day | 178 | 734 / 1,074 (−545) | 383 / 565 (−20) | 456 / 660 (−197) | 453 / 661 (−144) |
| After change | hot day | 3 | 645 / 838 (−620) | 395 / 515 (−315) | 388 / 492 (−206) | 433 / 545 (−329) |

## Weather gain

| Contrast | Gain, 694 normal days | Gain, 10 cold days | Differential, cold | Holm p | Gain, 10 hot days | Differential, hot | Holm p  |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost A to C | +14 [5, 23] | +76 [−24, 169] | +62 [−38, 155] | 1.00 | +67 [13, 118] | +53 [−2, 104] | 0.50 |
| XGBoost C to D | +9 [−13, 29] | +117 [8, 237] | +108 [−2, 230] | 0.50 | +71 [−84, 206] | +62 [−95, 200] | 1.00 |
| Random Forest A to C | +12 [7, 17] | +46 [−14, 99] | +35 [−27, 87] | 1.00 | +19 [−2, 42] | +7 [−15, 31] | 1.00 |
| Random Forest C to D | −8 [−27, 9] | +123 [26, 242] | +131 [32, 253] | 0.07 | +4 [−143, 129] | +13 [−135, 139] | 1.00 |
| Linear Regression A to C | −15 [−25, −6] | +126 [42, 209] | +141 [58, 224] | 0.01 | −257 [−350, −163] | −242 [−335, −147] | <.001 |
| Linear Regression C to D | −8 [−28, 12] | −33 [−139, 66] | −24 [−132, 74] | 1.00 | −365 [−474, −257] | −357 [−469, −247] | <.001 |
| SARIMA A to SARIMAX C | +3 [1, 6] | +44 [17, 72] | +40 [13, 69] | 0.02 | −59 [−93, −24] | −62 [−97, −27] | <.001 |
| SARIMAX C to D | +12 [10, 14] | +14 [6, 23] | +2 [−6, 12] | 1.00 | −30 [−56, −6] | −42 [−68, −17] | 0.01 |

## Sensitivity

| Condition | Period | Days | XGBoost D | SARIMAX D | XGBoost C | XGBoost A |
| --- | --- | --- | --- | --- | --- | --- |
| Tmax at least 25 C | Validation | 31 | 530 (+224) | 555 (−277) | 608 (+39) | 665 (+207) |
| Tmax at least 25 C | After change | 35 | 846 (−791) | 378 (−244) | 382 (−289) | 400 (−294) |
| Tmin below 0 C | Validation | 34 | 454 (+136) | 428 (+96) | 599 (+243) | 597 (+108) |
| Tmin below 0 C | Before change | 38 | 510 (+41) | 567 (+129) | 650 (+47) | 704 (−189) |
| Tmin below 0 C | After change | 4 | 1,117 (−731) | 713 (+305) | 771 (+9) | 824 (−36) |
| Tmax below 0 C | Before change | 2 | 437 (−426) | 338 (−198) | 504 (−480) | 640 (−636) |
| Tmax at least 25.82 C (pre-test 95th percentile) | Validation | 26 | 509 (+205) | 547 (−343) | 576 (+3) | 638 (+174) |
| Tmax at least 25.82 C (pre-test 95th percentile) | After change | 26 | 852 (−810) | 414 (−310) | 411 (−328) | 439 (−358) |
| Tmin at most -1.84 C (pre-test 5th percentile) | Validation | 13 | 463 (+264) | 466 (+341) | 631 (+444) | 641 (+316) |
| Tmin at most -1.84 C (pre-test 5th percentile) | Before change | 20 | 530 (+16) | 555 (+155) | 644 (+64) | 692 (−205) |
| Tmin at most -1.84 C (pre-test 5th percentile) | After change | 2 | 1,258 (−1,256) | 403 (−314) | 703 (−658) | 771 (−764) |
| Any primary extreme | Validation | 9 | 386 (+45) | 551 (−354) | 564 (+36) | 645 (+106) |
| Any primary extreme | Before change | 8 | 577 (−63) | 542 (+161) | 709 (+41) | 779 (−249) |
| Any primary extreme | After change | 3 | 645 (−620) | 395 (−315) | 388 (−206) | 433 (−329) |

## Worst days

| Model | Scope | Date | Weekday | MAE | Bias | Tmax | Solar (MJ/m²) | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | held-out year | 2022-12-26 | Mon | 2,201 | +2,201 | 9.7 | 2.0 | Boxing Day |
| XGBoost D | held-out year | 2023-04-03 | Mon | 1,553 | −1,504 | 9.4 | 20.8 | working day |
| XGBoost D | held-out year | 2023-09-24 | Sun | 1,521 | −307 | 19.4 | 15.5 | Sunday |
| XGBoost D | held-out year | 2023-05-30 | Tue | 1,474 | −1,034 | 16.0 | 20.1 | day next to a holiday |
| XGBoost D | held-out year | 2023-06-13 | Tue | 1,439 | −1,439 | 26.9 | 30.0 | working day |
| XGBoost D | held-out year | 2023-06-12 | Mon | 1,411 | −1,403 | 29.5 | 28.6 | working day |
| SARIMAX D | held-out year | 2022-12-26 | Mon | 2,296 | +2,296 | 9.7 | 2.0 | Boxing Day |
| SARIMAX D | held-out year | 2023-04-01 | Sat | 2,143 | −2,143 | 11.2 | 4.4 | Saturday |
| SARIMAX D | held-out year | 2023-04-27 | Thu | 1,793 | +1,793 | 13.0 | 21.9 | King's Day |
| SARIMAX D | held-out year | 2023-05-18 | Thu | 1,479 | +1,479 | 15.4 | 24.3 | Ascension Day |
| SARIMAX D | held-out year | 2023-05-29 | Mon | 1,453 | +1,453 | 17.1 | 27.4 | Whit Monday |
| SARIMAX D | held-out year | 2023-02-26 | Sun | 1,296 | +1,182 | 6.3 | 11.6 | Sunday |
| XGBoost D | validation | 2022-04-27 | Wed | 1,675 | +1,592 | 12.9 | 20.3 | King's Day |
| XGBoost D | validation | 2022-06-06 | Mon | 1,605 | +1,605 | 17.6 | 11.0 | Whit Monday |
| XGBoost D | validation | 2022-05-26 | Thu | 1,463 | +1,463 | 18.7 | 20.1 | Ascension Day |
| XGBoost D | validation | 2022-04-18 | Mon | 1,389 | +1,389 | 18.8 | 21.5 | Easter Monday |
| XGBoost D | validation | 2022-08-02 | Tue | 1,244 | +1,244 | 27.1 | 23.7 | working day |
| XGBoost D | validation | 2022-08-01 | Mon | 1,164 | +1,164 | 22.1 | 20.0 | working day |

## Effect sizes

| Contrast | XGBoost D, validation | XGBoost D, before change | XGBoost D, after change | SARIMAX D, validation | SARIMAX D, before change | SARIMAX D, after change |
| --- | --- | --- | --- | --- | --- | --- |
| Night against midday | −659 [−734, −587]; d = −1.25 | −681 [−809, −556]; d = −1.05 | −1,343 [−1,513, −1,176]; d = −1.73 | −822 [−920, −725]; d = −1.02 | −1,030 [−1,245, −828]; d = −1.20 | −258 [−359, −170]; d = −0.54 |
| Public holiday against working day | +516 [285, 847]; d = 2.31 | +969 [406, 1,270]; d = 4.50 | +4 [−149, 166]; d = 0.01 | +414 [110, 777]; d = 1.38 | +703 [−90, 1,123]; d = 2.45 | +623 [228, 1,138]; d = 2.65 |
| Day next to a holiday against working day | +143 [48, 250]; d = 0.71 | +460 [152, 772]; d = 2.27 | +294 [113, 516]; d = 0.92 | +22 [−129, 182]; d = 0.08 | +27 [−318, 377]; d = 0.10 | +40 [−91, 191]; d = 0.20 |
| Low against middle demand | +220 [166, 274]; d = 0.36 | +97 [−16, 191]; d = 0.10 | −151 [−225, −67]; d = −0.51 | +113 [54, 174]; d = 0.07 | +1 [−126, 135]; d = −0.10 | −33 [−90, 31]; d = −0.31 |
| High against middle demand | +96 [46, 155]; d = 0.26 | +11 [−78, 89]; d = 0.13 | +614 [503, 727]; d = 1.05 | +92 [23, 183]; d = 0.26 | +69 [−49, 190]; d = 0.19 | +87 [19, 156]; d = 0.62 |
| Top 10% demand hours against other hours | −70 [−124, −10]; d = 0.21 | −90 [−192, 2]; d = −0.23 | +174 [−37, 478]; d = 0.32 | −106 [−183, −23]; d = 0.15 | −26 [−146, 96]; d = −0.15 | +468 [224, 877]; d = 1.05 |
| Warm third against middle third | +200 [124, 281]; d = 1.16 | +200 [75, 364]; d = 0.77 | +163 [−26, 345]; d = 1.22 | +233 [151, 314]; d = 1.01 | +116 [−88, 413]; d = 0.73 | −64 [−195, 52]; d = 0.42 |
| Cold third against middle third | −80 [−139, −19]; d = −0.80 | −71 [−138, −6]; d = −0.78 | −116 [−298, 86]; d = −0.91 | −121 [−211, −34]; d = −0.70 | −52 [−169, 65]; d = −0.69 | −80 [−177, 16]; d = −0.59 |
| Sunny against partly sunny day | +43 [−23, 117]; d = 0.18 | n/a | +274 [158, 389]; d = 0.96 | −46 [−155, 57]; d = −0.16 | n/a | +10 [−95, 106]; d = 0.04 |
| Cloudy against partly sunny day | −124 [−185, −54]; d = −0.61 | −223 [−341, −103]; d = −0.94 | −52 [−245, 155]; d = −0.18 | −136 [−241, −33]; d = −0.44 | −190 [−381, 7]; d = −0.67 | +113 [−133, 353]; d = 0.36 |
| Hot against normal day | −68 [−191, 22]; d = −0.29 | n/a | −90 [−352, 110]; d = −0.28 | +111 [−169, 286]; d = 0.37 | n/a | +12 [−169, 270]; d = 0.04 |
| Cold against normal day | −149 [−254, −47]; d = −0.63 | +72 [−56, 251]; d = 0.29 | n/a | −104 [−262, 54]; d = −0.35 | +35 [−110, 313]; d = 0.12 | n/a |

## Late September

| Model | MAE, last nine days, against file | MAE, last nine days, against platform | After-change MAE, all 181 days | After-change MAE, without the last nine days |
| --- | --- | --- | --- | --- |
| XGBoost D | 789 | 390 | 733 | 730 |
| XGBoost C | 639 | 385 | 455 | 445 |
| SARIMAX D | 720 | 462 | 383 | 365 |
| Polynomial LR D | 646 | 335 | 677 | 678 |
| Random Forest D | 776 | 396 | 695 | 691 |
| Weekly naive | 620 | 453 | 488 | 482 |

## Generalization by group

| Group | Training | Validation | Before change | After change | Validation / training | Before / training | After / training |
| --- | --- | --- | --- | --- | --- | --- | --- |
| night 00-05 | 182 | 220 | 278 | 234 | 1.21 | 1.53 | 1.29 |
| morning 06-10 | 375 | 503 | 552 | 740 | 1.34 | 1.47 | 1.97 |
| midday 11-15 | 553 | 879 | 960 | 1,578 | 1.59 | 1.73 | 2.85 |
| evening 16-20 | 322 | 446 | 420 | 738 | 1.39 | 1.30 | 2.29 |
| late 21-23 | 216 | 276 | 291 | 301 | 1.27 | 1.34 | 1.39 |
| working day | 331 | 460 | 491 | 776 | 1.39 | 1.48 | 2.34 |
| day next to a holiday | 439 | 604 | 951 | 1,070 | 1.38 | 2.17 | 2.44 |
| Saturday | 273 | 396 | 492 | 556 | 1.45 | 1.80 | 2.04 |
| Sunday | 277 | 445 | 450 | 592 | 1.60 | 1.62 | 2.14 |
| public holiday | 773 | 976 | 1,460 | 780 | 1.26 | 1.89 | 1.01 |
| low demand | 335 | 575 | 570 | 367 | 1.72 | 1.70 | 1.10 |
| middle demand | 296 | 355 | 473 | 519 | 1.20 | 1.59 | 1.75 |
| high demand | 367 | 451 | 483 | 1,132 | 1.23 | 1.32 | 3.08 |

## Generalization overall

| Model | Training | Validation | Before change | After change | Validation / training | After / training |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | 333 | 470 | 508 | 733 | 1.41 | 2.20 |
| XGBoost C | 433 | 598 | 580 | 455 | 1.38 | 1.05 |
| Random Forest D | 278 | 503 | 542 | 695 | 1.81 | 2.50 |
| Polynomial LR D | 456 | 492 | 551 | 677 | 1.08 | 1.48 |

## Out of range

| Variable | Pre-test range | Held-out hours outside | Days | XGBoost D MAE outside | SARIMAX D MAE outside |
| --- | --- | --- | --- | --- | --- |
| forecast temperature | -9.0 to 34.6 | 0 | 0 | n/a | n/a |
| forecast humidity | 23.9 to 100.0 | 6 | 2 | 1,505 | 341 |
| forecast radiation | 0.0 to 3.3 | 2 | 1 | 2,420 | 566 |
| observed demand | 5383.2 to 17749.4 | 0 | 0 | n/a | n/a |

## Disparity

| Model | Grouping | Period | Worst group | Worst MAE | Best group | Gap | Best/worst | Largest absolute bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Part of day | Validation | midday 11-15 | 879 | night 00-05 | 659 | 0.25 | 416 |
| XGBoost D | Part of day | Before change | midday 11-15 | 960 | night 00-05 | 681 | 0.29 | 424 |
| XGBoost D | Part of day | After change | midday 11-15 | 1,578 | night 00-05 | 1,343 | 0.15 | 1,508 |
| XGBoost D | Day type | Validation | public holiday | 976 | Saturday | 580 | 0.41 | 866 |
| XGBoost D | Day type | Before change | Saturday | 492 | Sunday | 42 | 0.92 | 183 |
| XGBoost D | Day type | After change | day next to a holiday | 1,070 | Saturday | 514 | 0.52 | 747 |
| XGBoost D | Demand band | Validation | low demand | 575 | middle demand | 220 | 0.62 | 470 |
| XGBoost D | Demand band | Before change | low demand | 570 | middle demand | 97 | 0.83 | 484 |
| XGBoost D | Demand band | After change | high demand | 1,132 | low demand | 765 | 0.32 | 1,038 |
| XGBoost D | Season | Validation | summer | 552 | autumn | 158 | 0.71 | 293 |
| XGBoost D | Season | Before change | spring | 672 | autumn | 243 | 0.64 | 422 |
| XGBoost D | Season | After change | spring | 840 | summer | 167 | 0.80 | 647 |
| XGBoost D | Sky | Validation | sunny day | 552 | cloudy day | 167 | 0.70 | 373 |
| XGBoost D | Sky | Before change | partly sunny day | 689 | cloudy day | 223 | 0.68 | 620 |
| XGBoost D | Sky | After change | sunny day | 854 | cloudy day | 327 | 0.62 | 724 |
| XGBoost D | Temperature third | Validation | warm third | 625 | cold third | 280 | 0.55 | 351 |
| XGBoost D | Temperature third | Before change | warm third | 724 | cold third | 271 | 0.63 | 481 |
| XGBoost D | Temperature third | After change | warm third | 797 | cold third | 279 | 0.65 | 667 |
| SARIMAX D | Part of day | Validation | midday 11-15 | 996 | night 00-05 | 822 | 0.17 | 10 |
| SARIMAX D | Part of day | Before change | midday 11-15 | 1,195 | night 00-05 | 1,030 | 0.14 | 57 |
| SARIMAX D | Part of day | After change | midday 11-15 | 491 | night 00-05 | 258 | 0.47 | 49 |
| SARIMAX D | Day type | Validation | public holiday | 890 | Saturday | 445 | 0.50 | 570 |
| SARIMAX D | Day type | Before change | working day | 508 | Sunday | 73 | 0.86 | 28 |
| SARIMAX D | Day type | After change | public holiday | 967 | Sunday | 641 | 0.34 | 741 |
| SARIMAX D | Demand band | Validation | low demand | 530 | middle demand | 113 | 0.79 | 192 |
| SARIMAX D | Demand band | Before change | high demand | 549 | middle demand | 69 | 0.87 | 283 |
| SARIMAX D | Demand band | After change | high demand | 442 | low demand | 120 | 0.73 | 183 |
| SARIMAX D | Season | Validation | summer | 588 | winter | 202 | 0.66 | 96 |
| SARIMAX D | Season | Before change | spring | 759 | autumn | 344 | 0.55 | 117 |
| SARIMAX D | Season | After change | autumn | 473 | summer | 161 | 0.66 | 54 |
| SARIMAX D | Sky | Validation | partly sunny day | 562 | cloudy day | 136 | 0.76 | 156 |
| SARIMAX D | Sky | Before change | partly sunny day | 663 | cloudy day | 190 | 0.71 | 583 |
| SARIMAX D | Sky | After change | cloudy day | 477 | partly sunny day | 113 | 0.76 | 273 |
| SARIMAX D | Temperature third | Validation | warm third | 678 | cold third | 355 | 0.48 | 36 |
| SARIMAX D | Temperature third | Before change | warm third | 639 | cold third | 168 | 0.74 | 46 |
| SARIMAX D | Temperature third | After change | middle third | 429 | cold third | 80 | 0.81 | 43 |
| XGBoost C | Part of day | Validation | midday 11-15 | 1,187 | night 00-05 | 917 | 0.23 | 374 |
| XGBoost C | Part of day | Before change | midday 11-15 | 1,212 | late 21-23 | 922 | 0.24 | 130 |
| XGBoost C | Part of day | After change | midday 11-15 | 597 | night 00-05 | 325 | 0.46 | 410 |
| XGBoost C | Day type | Validation | public holiday | 1,032 | Saturday | 495 | 0.52 | 816 |
| XGBoost C | Day type | Before change | working day | 579 | Saturday | 70 | 0.88 | 69 |
| XGBoost C | Day type | After change | public holiday | 957 | Sunday | 594 | 0.38 | 359 |
| XGBoost C | Demand band | Validation | low demand | 708 | middle demand | 262 | 0.63 | 528 |
| XGBoost C | Demand band | Before change | high demand | 633 | middle demand | 131 | 0.79 | 450 |
| XGBoost C | Demand band | After change | high demand | 604 | low demand | 282 | 0.53 | 499 |
| XGBoost C | Season | Validation | spring | 753 | autumn | 274 | 0.64 | 215 |
| XGBoost C | Season | Before change | spring | 693 | autumn | 172 | 0.75 | 49 |
| XGBoost C | Season | After change | spring | 659 | summer | 329 | 0.50 | 396 |
| XGBoost C | Sky | Validation | sunny day | 703 | cloudy day | 207 | 0.70 | 402 |
| XGBoost C | Sky | Before change | partly sunny day | 738 | cloudy day | 195 | 0.74 | 614 |
| XGBoost C | Sky | After change | cloudy day | 660 | sunny day | 246 | 0.63 | 454 |
| XGBoost C | Temperature third | Validation | warm third | 796 | cold third | 374 | 0.53 | 273 |
| XGBoost C | Temperature third | Before change | warm third | 772 | cold third | 219 | 0.72 | 148 |
| XGBoost C | Temperature third | After change | middle third | 554 | warm third | 151 | 0.73 | 202 |

## Disparity compact

**XGBoost D**

| Grouping | Validation | Before change | After change |
| --- | --- | --- | --- |
| Part of day | midday 11-15: 879; gap 659; ratio 0.25 | midday 11-15: 960; gap 681; ratio 0.29 | midday 11-15: 1,578; gap 1,343; ratio 0.15 |
| Day type | public holiday: 976; gap 580; ratio 0.41 | Saturday: 492; gap 42; ratio 0.92 | day next to a holiday: 1,070; gap 514; ratio 0.52 |
| Demand band | low demand: 575; gap 220; ratio 0.62 | low demand: 570; gap 97; ratio 0.83 | high demand: 1,132; gap 765; ratio 0.32 |
| Season | summer: 552; gap 158; ratio 0.71 | spring: 672; gap 243; ratio 0.64 | spring: 840; gap 167; ratio 0.80 |
| Sky | sunny day: 552; gap 167; ratio 0.70 | partly sunny day: 689; gap 223; ratio 0.68 | sunny day: 854; gap 327; ratio 0.62 |
| Temperature third | warm third: 625; gap 280; ratio 0.55 | warm third: 724; gap 271; ratio 0.63 | warm third: 797; gap 279; ratio 0.65 |

**SARIMAX D**

| Grouping | Validation | Before change | After change |
| --- | --- | --- | --- |
| Part of day | midday 11-15: 996; gap 822; ratio 0.17 | midday 11-15: 1,195; gap 1,030; ratio 0.14 | midday 11-15: 491; gap 258; ratio 0.47 |
| Day type | public holiday: 890; gap 445; ratio 0.50 | working day: 508; gap 73; ratio 0.86 | public holiday: 967; gap 641; ratio 0.34 |
| Demand band | low demand: 530; gap 113; ratio 0.79 | high demand: 549; gap 69; ratio 0.87 | high demand: 442; gap 120; ratio 0.73 |
| Season | summer: 588; gap 202; ratio 0.66 | spring: 759; gap 344; ratio 0.55 | autumn: 473; gap 161; ratio 0.66 |
| Sky | partly sunny day: 562; gap 136; ratio 0.76 | partly sunny day: 663; gap 190; ratio 0.71 | cloudy day: 477; gap 113; ratio 0.76 |
| Temperature third | warm third: 678; gap 355; ratio 0.48 | warm third: 639; gap 168; ratio 0.74 | middle third: 429; gap 80; ratio 0.81 |

**XGBoost C**

| Grouping | Validation | Before change | After change |
| --- | --- | --- | --- |
| Part of day | midday 11-15: 1,187; gap 917; ratio 0.23 | midday 11-15: 1,212; gap 922; ratio 0.24 | midday 11-15: 597; gap 325; ratio 0.46 |
| Day type | public holiday: 1,032; gap 495; ratio 0.52 | working day: 579; gap 70; ratio 0.88 | public holiday: 957; gap 594; ratio 0.38 |
| Demand band | low demand: 708; gap 262; ratio 0.63 | high demand: 633; gap 131; ratio 0.79 | high demand: 604; gap 282; ratio 0.53 |
| Season | spring: 753; gap 274; ratio 0.64 | spring: 693; gap 172; ratio 0.75 | spring: 659; gap 329; ratio 0.50 |
| Sky | sunny day: 703; gap 207; ratio 0.70 | partly sunny day: 738; gap 195; ratio 0.74 | cloudy day: 660; gap 246; ratio 0.63 |
| Temperature third | warm third: 796; gap 374; ratio 0.53 | warm third: 772; gap 219; ratio 0.72 | middle third: 554; gap 151; ratio 0.73 |

## Parity

| Model | Period | Grouping | Range of mean forecasts | Range of mean actual demand | Range of mean errors |
| --- | --- | --- | --- | --- | --- |
| XGBoost D | Validation | daypart | 2,407 | 2,382 | 424 |
| XGBoost D | Validation | day type | 1,642 | 1,749 | 768 |
| XGBoost D | Before change | daypart | 3,739 | 3,746 | 417 |
| XGBoost D | Before change | day type | 1,477 | 1,416 | 87 |
| XGBoost D | After change | daypart | 1,782 | 2,346 | 1,540 |
| XGBoost D | After change | day type | 1,422 | 1,603 | 752 |
| SARIMAX D | Validation | daypart | 2,367 | 2,382 | 19 |
| SARIMAX D | Validation | day type | 1,718 | 1,749 | 598 |
| SARIMAX D | Before change | daypart | 3,790 | 3,746 | 52 |
| SARIMAX D | Before change | day type | 1,404 | 1,416 | 24 |
| SARIMAX D | After change | daypart | 2,297 | 2,346 | 50 |
| SARIMAX D | After change | day type | 1,561 | 1,603 | 821 |

## Contrasts

| Contrast | Part of day | Validation | Before change | After change |
| --- | --- | --- | --- | --- |
| Adding humidity and radiation: XGBoost C to D | night 00-05 | +50 [31, 70] | +26 [5, 46] | +38 [17, 58] |
| Adding humidity and radiation: XGBoost C to D | morning 06-10 | +99 [68, 130] | +36 [−10, 80] | −198 [−306, −94] |
| Adding humidity and radiation: XGBoost C to D | midday 11-15 | +308 [239, 377] | +253 [149, 359] | −980 [−1,151, −797] |
| Adding humidity and radiation: XGBoost C to D | evening 16-20 | +102 [71, 135] | +26 [−5, 56] | −241 [−343, −137] |
| Adding humidity and radiation: XGBoost C to D | late 21-23 | +73 [41, 102] | 0 [−30, 31] | +66 [32, 103] |
| XGBoost D instead of SARIMAX D | night 00-05 | −46 [−69, −23] | −113 [−150, −81] | −2 [−33, 27] |
| XGBoost D instead of SARIMAX D | morning 06-10 | 0 [−37, 37] | −64 [−120, −9] | −315 [−425, −215] |
| XGBoost D instead of SARIMAX D | midday 11-15 | +117 [27, 199] | +236 [103, 386] | −1,087 [−1,251, −921] |
| XGBoost D instead of SARIMAX D | evening 16-20 | +37 [−5, 80] | −9 [−60, 47] | −292 [−382, −198] |
| XGBoost D instead of SARIMAX D | late 21-23 | −15 [−51, 21] | −40 [−82, 4] | +26 [−21, 75] |

## Mitigation

| Model | Mitigation | Period | MAE | RMSE | Bias | Worst part of day | Worst day type | Worst demand band | Largest bias by part of day |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | Frozen forecast | Validation | 470 | 677 | +151 | 879 | 976 | 575 | 416 |
| XGBoost D | Frozen forecast | Before change | 508 | 731 | +181 | 960 | 1,460 | 570 | 424 |
| XGBoost D | Frozen forecast | After change | 733 | 1,071 | −546 | 1,578 | 1,070 | 1,132 | 1,508 |
| XGBoost D | Rolling bias correction | Validation | 436 | 639 | +79 | 796 | 896 | 481 | 216 |
| XGBoost D | Rolling bias correction | Before change | 473 | 697 | +95 | 936 | 1,241 | 497 | 220 |
| XGBoost D | Rolling bias correction | After change | 555 | 797 | −280 | 1,064 | 856 | 830 | 781 |
| XGBoost D | Holiday indicator | Validation | 459 | 655 | +145 | 860 | 702 | 557 | 411 |
| XGBoost D | Holiday indicator | Before change | 489 | 706 | +195 | 934 | 915 | 557 | 454 |
| XGBoost D | Holiday indicator | After change | 716 | 1,042 | −540 | 1,553 | 1,007 | 1,099 | 1,482 |
| Random Forest D | Frozen forecast | Validation | 503 | 737 | +153 | 976 | 1,049 | 610 | 350 |
| Random Forest D | Frozen forecast | Before change | 542 | 776 | +157 | 1,028 | 1,715 | 594 | 283 |
| Random Forest D | Frozen forecast | After change | 695 | 1,021 | −499 | 1,453 | 982 | 1,119 | 1,417 |
| Random Forest D | Rolling bias correction | Validation | 473 | 704 | +79 | 900 | 927 | 522 | 182 |
| Random Forest D | Rolling bias correction | Before change | 507 | 749 | +86 | 1,024 | 1,410 | 539 | 151 |
| Random Forest D | Rolling bias correction | After change | 531 | 766 | −256 | 968 | 789 | 790 | 732 |
| Polynomial LR D | Frozen forecast | Validation | 492 | 684 | +67 | 805 | 966 | 590 | 201 |
| Polynomial LR D | Frozen forecast | Before change | 551 | 764 | +319 | 960 | 1,443 | 707 | 545 |
| Polynomial LR D | Frozen forecast | After change | 677 | 954 | −469 | 1,355 | 888 | 947 | 1,224 |
| Polynomial LR D | Rolling bias correction | Validation | 468 | 664 | +38 | 792 | 928 | 549 | 107 |
| Polynomial LR D | Rolling bias correction | Before change | 495 | 708 | +161 | 930 | 1,214 | 591 | 277 |
| Polynomial LR D | Rolling bias correction | After change | 555 | 762 | −242 | 996 | 811 | 721 | 628 |
| Polynomial LR D | Holiday indicator | Validation | 487 | 666 | +67 | 787 | 835 | 583 | 199 |
| Polynomial LR D | Holiday indicator | Before change | 541 | 746 | +318 | 946 | 994 | 698 | 550 |
| Polynomial LR D | Holiday indicator | After change | 673 | 948 | −472 | 1,360 | 926 | 938 | 1,235 |
| XGBoost C | Frozen forecast | Validation | 598 | 870 | +102 | 1,187 | 1,032 | 708 | 374 |
| XGBoost C | Frozen forecast | Before change | 580 | 866 | +30 | 1,212 | 1,359 | 633 | 130 |
| XGBoost C | Frozen forecast | After change | 455 | 657 | −197 | 597 | 957 | 604 | 410 |
| XGBoost C | Rolling bias correction | Validation | 571 | 849 | +54 | 1,128 | 975 | 640 | 193 |
| XGBoost C | Rolling bias correction | Before change | 572 | 889 | +11 | 1,254 | 1,176 | 626 | 63 |
| XGBoost C | Rolling bias correction | After change | 419 | 613 | −94 | 522 | 1,039 | 514 | 204 |
| SARIMAX D | Frozen forecast | Validation | 489 | 773 | +4 | 996 | 890 | 530 | 10 |
| SARIMAX D | Frozen forecast | Before change | 509 | 824 | +34 | 1,195 | 1,212 | 549 | 57 |
| SARIMAX D | Frozen forecast | After change | 383 | 564 | −25 | 491 | 967 | 442 | 49 |
| SARIMAX D | Rolling bias correction | Validation | 513 | 811 | +4 | 1,057 | 869 | 574 | 8 |
| SARIMAX D | Rolling bias correction | Before change | 527 | 886 | +18 | 1,295 | 1,022 | 556 | 30 |
| SARIMAX D | Rolling bias correction | After change | 391 | 581 | −12 | 496 | 997 | 434 | 26 |

## Mitigation compact

| Model | MAE, validation | Largest bias by part of day, validation | MAE, before change | Largest bias by part of day, before change | MAE, after change | Largest bias by part of day, after change |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost D | 470 → 436 | 416 → 216 | 508 → 473 | 424 → 220 | 733 → 555 | 1,508 → 781 |
| Random Forest D | 503 → 473 | 350 → 182 | 542 → 507 | 283 → 151 | 695 → 531 | 1,417 → 732 |
| Polynomial LR D | 492 → 468 | 201 → 107 | 551 → 495 | 545 → 277 | 677 → 555 | 1,224 → 628 |
| Linear Regression D | 530 → 503 | 187 → 101 | 587 → 525 | 587 → 294 | 745 → 602 | 1,369 → 703 |
| XGBoost C | 598 → 571 | 374 → 193 | 580 → 572 | 130 → 63 | 455 → 419 | 410 → 204 |
| SARIMAX D | 489 → 513 | 10 → 8 | 509 → 527 | 57 → 30 | 383 → 391 | 49 → 26 |

## Fairness after mitigation

| Forecast | Period | MAE | Worst part of day | Gap, part of day | Worst day type | Gap, day type | Worst demand band | Gap, demand band |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen | Validation | 470 | 879 | 659 | 976 | 580 | 575 | 220 |
| Frozen | Before change | 508 | 960 | 681 | 1,460 | 1,010 | 570 | 97 |
| Frozen | After change | 733 | 1,578 | 1,343 | 1,070 | 514 | 1,132 | 765 |
| Rolling correction | Validation | 436 | 796 | 593 | 896 | 529 | 481 | 126 |
| Rolling correction | Before change | 473 | 936 | 697 | 1,241 | 845 | 497 | 59 |
| Rolling correction | After change | 555 | 1,064 | 839 | 856 | 443 | 830 | 530 |
| Holiday indicator | Validation | 459 | 860 | 645 | 702 | 309 | 557 | 203 |
| Holiday indicator | Before change | 489 | 934 | 668 | 915 | 489 | 557 | 104 |
| Holiday indicator | After change | 716 | 1,553 | 1,319 | 1,007 | 460 | 1,099 | 731 |

## Holiday groups

| Day type | Validation, frozen | Validation, rolling | Validation, indicator | Before change, frozen | Before change, rolling | Before change, indicator | After change, frozen | After change, rolling | After change, indicator |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| working day | 460 | 429 | 455 | 491 | 463 | 485 | 776 | 582 | 752 |
| day next to a holiday | 604 | 536 | 639 | 951 | 961 | 915 | 1,070 | 856 | 1,007 |
| Saturday | 396 | 367 | 394 | 492 | 452 | 481 | 556 | 425 | 547 |
| Sunday | 445 | 407 | 448 | 450 | 396 | 426 | 592 | 413 | 575 |
| public holiday | 976 | 896 | 702 | 1,460 | 1,241 | 870 | 780 | 720 | 890 |

## Correction grid

| Window (days) | Shrinkage | Mean validation MAE before | After | Gain |
| --- | --- | --- | --- | --- |
| 7 | 0.5 | 557 | 533 | +25 |
| 7 | 1.0 | 557 | 566 | −9 |
| 14 | 0.5 | 557 | 541 | +17 |
| 14 | 1.0 | 557 | 561 | −4 |
| 28 | 0.5 | 557 | 540 | +18 |
| 28 | 1.0 | 557 | 544 | +13 |
| 56 | 0.5 | 557 | 540 | +17 |
| 56 | 1.0 | 557 | 537 | +20 |

## Regional

| Period | Daily measure | XGBoost D | SARIMAX D | XGBoost C |
| --- | --- | --- | --- | --- |
| Before the change (533 days) | Temperature spread across stations | +1 [−19, 20] | −5 [−25, 16] | +3 [−19, 25] |
| Before the change (533 days) | Radiation spread across stations | −26 [−50, −2] | −18 [−62, 26] | −98 [−129, −66] |
| Before the change (533 days) | De Bilt temperature minus national mean | −6 [−24, 12] | +4 [−17, 24] | −12 [−34, 11] |
| Before the change (533 days) | De Bilt radiation minus national mean | −9 [−30, 13] | −4 [−40, 31] | −32 [−59, −5] |
| After the change (181 days) | Temperature spread across stations | +58 [8, 108] | −20 [−62, 22] | −30 [−75, 14] |
| After the change (181 days) | Radiation spread across stations | −79 [−146, −12] | −39 [−93, 15] | −6 [−55, 44] |
| After the change (181 days) | De Bilt temperature minus national mean | +54 [16, 92] | +2 [−36, 40] | −17 [−47, 12] |
| After the change (181 days) | De Bilt radiation minus national mean | −56 [−95, −17] | −47 [−82, −13] | −46 [−76, −17] |
