const RECORDED_EXAMPLES = [
  {
    "title": "Cap",
    "category": "cap0",
    "instance": "hole0",
    "defect": "hole",
    "initial": 4,
    "frames": [
      {
        "view": 0,
        "image": "assets/cap0-00.webp",
        "overlay": "assets/cap0-00-overlay.webp",
        "pixels": 0
      },
      {
        "view": 1,
        "image": "assets/cap0-01.webp",
        "overlay": "assets/cap0-01-overlay.webp",
        "pixels": 0
      },
      {
        "view": 7,
        "image": "assets/cap0-07.webp",
        "overlay": "assets/cap0-07-overlay.webp",
        "pixels": 0
      },
      {
        "view": 14,
        "image": "assets/cap0-14.webp",
        "overlay": "assets/cap0-14-overlay.webp",
        "pixels": 630
      },
      {
        "view": 24,
        "image": "assets/cap0-24.webp",
        "overlay": "assets/cap0-24-overlay.webp",
        "pixels": 1035
      },
      {
        "view": 32,
        "image": "assets/cap0-32.webp",
        "overlay": "assets/cap0-32-overlay.webp",
        "pixels": 942
      },
      {
        "view": 41,
        "image": "assets/cap0-41.webp",
        "overlay": "assets/cap0-41-overlay.webp",
        "pixels": 945
      },
      {
        "view": 45,
        "image": "assets/cap0-45.webp",
        "overlay": "assets/cap0-45-overlay.webp",
        "pixels": 888
      }
    ]
  },
  {
    "title": "Bucket",
    "category": "bucket0",
    "instance": "crak4",
    "defect": "crack",
    "initial": 4,
    "frames": [
      {
        "view": 0,
        "image": "assets/bucket0-00.webp",
        "overlay": "assets/bucket0-00-overlay.webp",
        "pixels": 0
      },
      {
        "view": 5,
        "image": "assets/bucket0-05.webp",
        "overlay": "assets/bucket0-05-overlay.webp",
        "pixels": 0
      },
      {
        "view": 6,
        "image": "assets/bucket0-06.webp",
        "overlay": "assets/bucket0-06-overlay.webp",
        "pixels": 0
      },
      {
        "view": 1,
        "image": "assets/bucket0-01.webp",
        "overlay": "assets/bucket0-01-overlay.webp",
        "pixels": 664
      },
      {
        "view": 2,
        "image": "assets/bucket0-02.webp",
        "overlay": "assets/bucket0-02-overlay.webp",
        "pixels": 2291
      },
      {
        "view": 11,
        "image": "assets/bucket0-11.webp",
        "overlay": "assets/bucket0-11-overlay.webp",
        "pixels": 2251
      },
      {
        "view": 13,
        "image": "assets/bucket0-13.webp",
        "overlay": "assets/bucket0-13-overlay.webp",
        "pixels": 2193
      },
      {
        "view": 25,
        "image": "assets/bucket0-25.webp",
        "overlay": "assets/bucket0-25-overlay.webp",
        "pixels": 1131
      }
    ]
  },
  {
    "title": "Bag",
    "category": "bag0",
    "instance": "bulge0",
    "defect": "bulge",
    "initial": 4,
    "frames": [
      {
        "view": 0,
        "image": "assets/bag0-00.webp",
        "overlay": "assets/bag0-00-overlay.webp",
        "pixels": 0
      },
      {
        "view": 11,
        "image": "assets/bag0-11.webp",
        "overlay": "assets/bag0-11-overlay.webp",
        "pixels": 0
      },
      {
        "view": 12,
        "image": "assets/bag0-12.webp",
        "overlay": "assets/bag0-12-overlay.webp",
        "pixels": 0
      },
      {
        "view": 5,
        "image": "assets/bag0-05.webp",
        "overlay": "assets/bag0-05-overlay.webp",
        "pixels": 1754
      },
      {
        "view": 6,
        "image": "assets/bag0-06.webp",
        "overlay": "assets/bag0-06-overlay.webp",
        "pixels": 3027
      },
      {
        "view": 7,
        "image": "assets/bag0-07.webp",
        "overlay": "assets/bag0-07-overlay.webp",
        "pixels": 2818
      },
      {
        "view": 18,
        "image": "assets/bag0-18.webp",
        "overlay": "assets/bag0-18-overlay.webp",
        "pixels": 2307
      },
      {
        "view": 19,
        "image": "assets/bag0-19.webp",
        "overlay": "assets/bag0-19-overlay.webp",
        "pixels": 1719
      }
    ]
  }
];
const PERCEPTION_SHOWCASE = [
  {
    "category": "bag0",
    "title": "Bag",
    "instance": "bag0 / bulge",
    "note": "Lower-right bulge",
    "query": "assets/det-bag0-query.webp",
    "reference": "assets/det-bag0-ref.webp",
    "heatmap": "assets/det-bag0-heat.webp",
    "gt": "assets/det-bag0-gt.webp",
    "anomaly_score": 0.4159,
    "normal_score": 0.3344
  },
  {
    "category": "bottle3",
    "title": "Bottle",
    "instance": "bottle3 / bulge",
    "note": "Shoulder protrusion",
    "query": "assets/det-bottle3-query.webp",
    "reference": "assets/det-bottle3-ref.webp",
    "heatmap": "assets/det-bottle3-heat.webp",
    "gt": "assets/det-bottle3-gt.webp",
    "anomaly_score": 0.4517,
    "normal_score": 0.3507
  },
  {
    "category": "bowl5",
    "title": "Bowl",
    "instance": "bowl5 / broken",
    "note": "Chipped rim notch",
    "query": "assets/det-bowl5-query.webp",
    "reference": "assets/det-bowl5-ref.webp",
    "heatmap": "assets/det-bowl5-heat.webp",
    "gt": "assets/det-bowl5-gt.webp",
    "anomaly_score": 0.3649,
    "normal_score": 0.2994
  }
];
const ACQUISITION_REPLAY = [
  {
    "step": 1,
    "pose": 1,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 1",
    "z": 16.598,
    "s_raw": 0.4592,
    "visible": true,
    "image": "assets/bag0-acquired-01.webp",
    "cell": "assets/bag0-cell-01.webp"
  },
  {
    "step": 2,
    "pose": 4,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 4",
    "z": 14.254,
    "s_raw": 0.4149,
    "visible": true,
    "image": "assets/bag0-acquired-02.webp",
    "cell": "assets/bag0-cell-02.webp"
  },
  {
    "step": 3,
    "pose": 5,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 5",
    "z": 13.501,
    "s_raw": 0.4388,
    "visible": true,
    "image": "assets/bag0-acquired-03.webp",
    "cell": "assets/bag0-cell-03.webp"
  },
  {
    "step": 4,
    "pose": 2,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 2",
    "z": 0.446,
    "s_raw": 0.3588,
    "visible": false,
    "image": "assets/bag0-acquired-04.webp",
    "cell": "assets/bag0-cell-04.webp"
  },
  {
    "step": 5,
    "pose": 6,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 6",
    "z": -0.408,
    "s_raw": 0.3191,
    "visible": false,
    "image": "assets/bag0-acquired-05.webp",
    "cell": "assets/bag0-cell-05.webp"
  },
  {
    "step": 6,
    "pose": 8,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 8",
    "z": -0.824,
    "s_raw": 0.2955,
    "visible": false,
    "image": "assets/bag0-acquired-06.webp",
    "cell": "assets/bag0-cell-06.webp"
  },
  {
    "step": 7,
    "pose": 11,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 11",
    "z": 0.239,
    "s_raw": 0.2993,
    "visible": false,
    "image": "assets/bag0-acquired-07.webp",
    "cell": "assets/bag0-cell-07.webp"
  },
  {
    "step": 8,
    "pose": 12,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 12",
    "z": 12.693,
    "s_raw": 0.3799,
    "visible": true,
    "image": "assets/bag0-acquired-08.webp",
    "cell": "assets/bag0-cell-08.webp"
  },
  {
    "step": 9,
    "pose": 9,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 9",
    "z": 15.646,
    "s_raw": 0.3933,
    "visible": true,
    "image": "assets/bag0-acquired-09.webp",
    "cell": "assets/bag0-cell-09.webp"
  },
  {
    "step": 10,
    "pose": 10,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 10",
    "z": 12.793,
    "s_raw": 0.3661,
    "visible": true,
    "image": "assets/bag0-acquired-10.webp",
    "cell": "assets/bag0-cell-10.webp"
  },
  {
    "step": 11,
    "pose": 7,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 7",
    "z": -0.593,
    "s_raw": 0.318,
    "visible": false,
    "image": "assets/bag0-acquired-11.webp",
    "cell": "assets/bag0-cell-11.webp"
  },
  {
    "step": 12,
    "pose": 0,
    "defl": null,
    "stage": "suspect",
    "label": "Pose 0 (suspect)",
    "z": 23.064,
    "s_raw": 0.4622,
    "visible": true,
    "image": "assets/bag0-acquired-12.webp",
    "cell": "assets/bag0-cell-12.webp"
  },
  {
    "step": 13,
    "pose": 3,
    "defl": null,
    "stage": "coverage",
    "label": "Pose 3",
    "z": 20.878,
    "s_raw": 0.4591,
    "visible": true,
    "image": "assets/bag0-acquired-13.webp",
    "cell": "assets/bag0-cell-13.webp"
  },
  {
    "step": 14,
    "pose": null,
    "defl": 8.0,
    "stage": "refine",
    "label": "Refine +8\u00b0",
    "z": 8.827,
    "s_raw": 0.4469,
    "visible": true,
    "image": "assets/bag0-acquired-14.webp",
    "cell": "assets/bag0-cell-14.webp"
  },
  {
    "step": 15,
    "pose": null,
    "defl": -12.0,
    "stage": "refine",
    "label": "Refine -12\u00b0",
    "z": 10.659,
    "s_raw": 0.4497,
    "visible": true,
    "image": "assets/bag0-acquired-15.webp",
    "cell": "assets/bag0-cell-15.webp"
  }
];
