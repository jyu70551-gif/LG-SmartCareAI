import unittest
from reference_policy import is_excluded_reference,EXCLUDED_REFERENCES


class ReferencePolicyTests(unittest.TestCase):
    def test_exclusion_catches_name_and_renamed_identical_audio(self):
        name,digest=next(iter(EXCLUDED_REFERENCES.items()))
        self.assertTrue(is_excluded_reference('/different/folder/'+name))
        self.assertTrue(is_excluded_reference('renamed.wav',digest))
        self.assertFalse(is_excluded_reference('samsung_running_metallic_noise_original.mp3','unrelated'))
        self.assertFalse(is_excluded_reference('WM_noise3_watersupply.mp3','unrelated'))


if __name__=='__main__':unittest.main()
