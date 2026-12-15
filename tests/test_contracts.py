import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from roboiad.geometry import camera_from_reference, validate_pose, validate_intrinsics, composite


class CameraContractTests(unittest.TestCase):
    def test_crop_map_inverse_uses_exact_canvas_and_truncated_origin(self):
        from roboiad.geometry import restore_crop_map
        # Fractional origin makes rounding differ; the +2 canvas border matters.
        actual = restore_crop_map(np.ones((490, 490), np.float32), (30.7, 28.7, 21.8), (70, 60))
        expected = np.zeros((60, 70), np.float32)
        expected[17:39, 19:41] = 1
        np.testing.assert_array_equal(actual, expected)

    def test_crop_map_inverse_places_marker_without_coordinate_shift(self):
        from roboiad.geometry import restore_crop_map
        canvas = np.zeros((23, 23), np.float32)
        canvas[7, 9] = 1
        actual = restore_crop_map(canvas, (30.7, 28.7, 21.8), (70, 60))
        self.assertEqual(np.unravel_index(actual.argmax(), actual.shape), (24, 28))
        self.assertEqual(actual.sum(), 1)

    def test_robot_chain_uses_camera_from_reference(self):
        base_camera = np.eye(4)
        base_camera[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        base_camera[:3, 3] = [1, 2, 3]
        base_reference = np.eye(4)
        base_reference[:3, 3] = [4, 5, 6]
        actual = camera_from_reference(base_camera, base_reference)
        point_ref = np.array([0.2, 0.1, 0.4, 1])
        np.testing.assert_allclose(base_camera @ actual @ point_ref,
                                   base_reference @ point_ref)

    def test_reflection_is_not_a_rotation(self):
        pose = np.eye(4)
        pose[0, 0] = -1
        with self.assertRaises(ValueError):
            validate_pose(pose)

    def test_pose_must_be_finite(self):
        pose = np.eye(4)
        pose[0, 3] = np.nan
        with self.assertRaises(ValueError):
            validate_pose(pose)

    def test_intrinsics_require_positive_focal_lengths(self):
        with self.assertRaises(ValueError):
            validate_intrinsics([[0, 0, 10], [0, 100, 10], [0, 0, 1]])

    def test_mask_must_match_image(self):
        with self.assertRaises(ValueError):
            composite(np.zeros((8, 8, 3), np.uint8), np.ones((4, 4), np.uint8))

    def test_composite_preserves_foreground_and_whitens_background(self):
        image = np.full((4, 4, 3), 20, np.uint8)
        mask = np.zeros((4, 4), np.uint8)
        mask[1:3, 1:3] = 255
        result = np.asarray(composite(image, mask))
        self.assertEqual(result[0, 0, 0], 255)
        self.assertEqual(result[1, 1, 0], 20)

    def test_hull_honors_explicit_masks_for_white_objects(self):
        from roboiad.hull import visual_hull
        with tempfile.TemporaryDirectory() as directory:
            rgb = Path(directory)/'white.png'
            mask = Path(directory)/'mask.png'
            Image.fromarray(np.full((64,64,3),255,np.uint8)).save(rgb)
            Image.fromarray(np.full((64,64),255,np.uint8)).save(mask)
            cams=[]
            for center in [[0,0,-3],[3,0,0],[0,-3,0]]:
                center=np.array(center,dtype=float)
                f=-center/np.linalg.norm(center)
                up=np.array([0.,1.,0.]) if abs(f[1])<.9 else np.array([0.,0.,1.])
                right=np.cross(f,up);right/=np.linalg.norm(right)
                rotation=np.stack([right,np.cross(f,right),f])
                pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=-rotation@center
                cams.append(dict(p=str(rgb),mask=str(mask),w2c=pose,K=[[40,0,32],[0,40,32],[0,0,1]]))
            points,colors=visual_hull(cams,n1=8,n2=10)
        self.assertGreater(len(points),50)
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(colors,1.)

    def test_complete_three_category_model_payload_has_no_symlinks(self):
        root=Path(__file__).resolve().parents[1]
        availability=json.loads((root/'models/availability.json').read_text())
        self.assertEqual(len(availability['categories']),3)
        for category in availability['categories']:
            detector=root/'models'/category/'detector.pt'
            self.assertTrue(detector.is_file() and not detector.is_symlink())
            for t in range(4):
                directory=root/'models'/category/'templates'/f'template{t}'
                self.assertTrue((directory/'gs.pt').is_file() and not (directory/'gs.pt').is_symlink())
                self.assertEqual(json.loads((directory/'initialization.json').read_text())['initialization'],'visual_hull')
        self.assertTrue((root/'weights/dinov2_vitb14_reg4_pretrain.pth').is_file())


if __name__ == '__main__':
    unittest.main()
