package com.cropguardai

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.cropguardai.ui.CameraCaptureScreen
import com.cropguardai.ui.CropUiState
import com.cropguardai.ui.CropViewModel
import com.cropguardai.ui.ErrorScreen
import com.cropguardai.ui.HomeScreen
import com.cropguardai.ui.LoadingScreen
import com.cropguardai.ui.ResultScreen
import com.cropguardai.ui.theme.CropGuardTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            CropGuardTheme {
                val cropViewModel: CropViewModel = viewModel()
                val uiState by cropViewModel.uiState.collectAsStateWithLifecycle()
                var selectedImage by remember { mutableStateOf<Uri?>(null) }
                var showCamera by remember { mutableStateOf(false) }
                var pendingAnalysisUri by remember { mutableStateOf<Uri?>(null) }
                val permissionPrefs = remember {
                    getSharedPreferences("cropguard_permissions", MODE_PRIVATE)
                }
                var locationPermissionAsked by remember {
                    mutableStateOf(permissionPrefs.getBoolean("location_permission_asked", false))
                }

                val galleryPicker = rememberLauncherForActivityResult(
                    ActivityResultContracts.PickVisualMedia()
                ) { uri ->
                    if (uri != null) {
                        selectedImage = uri
                        cropViewModel.reset()
                    }
                }

                val cameraPermission = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestPermission()
                ) { granted ->
                    if (granted) showCamera = true
                    else Toast.makeText(this@MainActivity, "Camera permission denied. You can still upload a leaf image from the gallery.", Toast.LENGTH_LONG).show()
                }

                val locationPermission = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestMultiplePermissions()
                ) {
                    // Location is optional: without it, weather is skipped (risk shows as unknown).
                    // The decision is remembered so a denial does not trigger repeated prompts.
                    pendingAnalysisUri?.let { cropViewModel.analyze(it) }
                    pendingAnalysisUri = null
                }

                val startAnalysis: (Uri) -> Unit = { uri ->
                    pendingAnalysisUri = uri
                    val coarse = ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
                    if (coarse) {
                        cropViewModel.analyze(uri)
                        pendingAnalysisUri = null
                    } else if (!locationPermissionAsked) {
                        pendingAnalysisUri = uri
                        locationPermissionAsked = true
                        permissionPrefs.edit().putBoolean("location_permission_asked", true).apply()
                        locationPermission.launch(arrayOf(Manifest.permission.ACCESS_COARSE_LOCATION))
                    } else {
                        // Permission was previously declined; analyse without weather.
                        cropViewModel.analyze(uri)
                    }
                }

                BackHandler(enabled = showCamera) { showCamera = false }

                when {
                    showCamera -> CameraCaptureScreen(
                        onPhotoCaptured = { uri ->
                            selectedImage = uri
                            showCamera = false
                            cropViewModel.reset()
                        },
                        onClose = { showCamera = false }
                    )
                    uiState is CropUiState.Loading -> LoadingScreen()
                    uiState is CropUiState.Success -> ResultScreen(
                        imageUri = selectedImage,
                        result = (uiState as CropUiState.Success).result,
                        onAnalyzeAnother = {
                            cropViewModel.reset()
                            selectedImage = null
                        }
                    )
                    uiState is CropUiState.Error -> ErrorScreen(
                        message = (uiState as CropUiState.Error).message,
                        onRetry = { selectedImage?.let(startAnalysis) },
                        onChooseAnother = {
                            cropViewModel.reset()
                            selectedImage = null
                        }
                    )
                    else -> HomeScreen(
                        selectedImage = selectedImage,
                        onCapture = {
                            if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) showCamera = true
                            else cameraPermission.launch(Manifest.permission.CAMERA)
                        },
                        onGallery = {
                            galleryPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        },
                        onAnalyze = { selectedImage?.let(startAnalysis) },
                        onClearImage = {
                            selectedImage = null
                            cropViewModel.reset()
                        }
                    )
                }
            }
        }
    }
}
