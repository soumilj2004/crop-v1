package com.cropguardai.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.cropguardai.data.api.AnalyzeResponseDto
import com.cropguardai.data.repository.CropRepository
import com.cropguardai.data.repository.LocationRepository
import com.cropguardai.util.ImagePreprocessor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

sealed interface CropUiState {
    data object Idle : CropUiState
    data object Loading : CropUiState
    data class Success(val result: AnalyzeResponseDto) : CropUiState
    data class Error(val message: String) : CropUiState
}

class CropViewModel(application: Application) : AndroidViewModel(application) {
    private val repository = CropRepository(application)
    private val locationRepository = LocationRepository(application)
    private val _uiState = MutableStateFlow<CropUiState>(CropUiState.Idle)
    val uiState: StateFlow<CropUiState> = _uiState

    fun analyze(uri: Uri) {
        _uiState.value = CropUiState.Loading
        viewModelScope.launch {
            try {
                val coordinates = locationRepository.currentCoordinatesOrNull()
                val bitmap = ImagePreprocessor.loadBitmap(getApplication(), uri)
                try {
                    _uiState.value = CropUiState.Success(repository.analyze(bitmap, coordinates))
                } finally {
                    bitmap.recycle()
                }
            } catch (e: IllegalArgumentException) {
                _uiState.value = CropUiState.Error(e.message ?: "The selected image could not be processed.")
            } catch (e: OutOfMemoryError) {
                _uiState.value = CropUiState.Error("The phone ran out of memory while analysing the photo. Close other apps and try again.")
            } catch (e: Exception) {
                _uiState.value = CropUiState.Error(e.message ?: "Analysis failed unexpectedly. Please try again.")
            }
        }
    }

    fun reset() { _uiState.value = CropUiState.Idle }
}
