// Application State
let map;
let marker;
let importanceChart;
let batchData = null;
let currentBhk = '2';
let currentProximity = 'INLAND';
let featureImportances = null;

// BHK to Features Mapping
const BHK_CONFIGS = {
    '1': { total_rooms: 3, total_bedrooms: 1, households: 1, population: 2, label: '1 BHK' },
    '2': { total_rooms: 5, total_bedrooms: 2, households: 1, population: 3, label: '2 BHK' },
    '3': { total_rooms: 7, total_bedrooms: 3, households: 1, population: 4, label: '3 BHK' },
    '4': { total_rooms: 9, total_bedrooms: 4, households: 1, population: 5, label: '4 BHK' },
    'villa': { total_rooms: 12, total_bedrooms: 6, households: 2, population: 6, label: 'Luxury Villa' }
};

document.addEventListener("DOMContentLoaded", () => {
    initApp();
    setupEventListeners();
});

// 1. Initialise App Components
async function initApp() {
    // A. Leaflet Map setup (Bhopal center)
    const defaultLat = 23.2137;
    const defaultLng = 77.4322;
    
    map = L.map('map', {
        zoomControl: false, // hide default zoom to customize location
        scrollWheelZoom: true
    }).setView([defaultLat, defaultLng], 12);
    
    // Position zoom controls in bottom-right
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    // CartoDB Dark Matter tile layer
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
        maxZoom: 20
    }).addTo(map);

    // Marker setup
    marker = L.marker([defaultLat, defaultLng], {
        draggable: true
    }).addTo(map);

    // Sync coordinate input boxes
    marker.on('dragend', (e) => {
        const position = marker.getLatLng();
        document.getElementById('latitude').value = position.lat.toFixed(4);
        document.getElementById('longitude').value = position.lng.toFixed(4);
        calculateValuation();
    });

    map.on('click', (e) => {
        const lat = e.latlng.lat;
        const lng = e.latlng.lng;
        marker.setLatLng([lat, lng]);
        document.getElementById('latitude').value = lat.toFixed(4);
        document.getElementById('longitude').value = lng.toFixed(4);
        calculateValuation();
    });

    // B. Sync default BHK settings to advanced inputs
    syncBhkToForm(currentBhk);

    // C. Fetch metadata for chart and ranges
    try {
        const response = await fetch('/api/metadata');
        if (!response.ok) throw new Error("Metadata API load failure");
        const metadata = await response.json();
        
        featureImportances = metadata.feature_importances;
        renderChart(featureImportances);
    } catch (e) {
        console.error("Warning: Could not fetch metadata", e);
        renderChart(null);
    }
    
    // Initial Price Estimation
    calculateValuation();
}

// 2. Setup Interactions
function setupEventListeners() {
    // Slider values updates
    const incomeSlider = document.getElementById('monthly_income');
    incomeSlider.addEventListener('input', (e) => {
        const val = parseInt(e.target.value);
        let displayStr = "";
        if (val >= 100000) {
            displayStr = `₹${(val / 100000).toFixed(2)} Lakh/mo`;
        } else {
            displayStr = `₹${(val / 1000).toFixed(0)}K/mo`;
        }
        document.getElementById('income-display').textContent = displayStr;
        calculateValuation();
    });

    const ageSlider = document.getElementById('property_age');
    ageSlider.addEventListener('input', (e) => {
        document.getElementById('age-display').textContent = `${e.target.value} Years`;
        calculateValuation();
    });

    // BHK Button clicks
    const bhkBtns = document.querySelectorAll('.bhk-btn');
    bhkBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            bhkBtns.forEach(b => b.classList.remove('active'));
            
            const btnEl = e.currentTarget;
            btnEl.classList.add('active');
            
            currentBhk = btnEl.getAttribute('data-bhk');
            document.getElementById('bhk-val').textContent = BHK_CONFIGS[currentBhk].label;
            
            syncBhkToForm(currentBhk);
            calculateValuation();
        });
    });

    // Proximity cards clicks
    const proxCards = document.querySelectorAll('.prox-card');
    proxCards.forEach(card => {
        card.addEventListener('click', (e) => {
            proxCards.forEach(c => c.classList.remove('active'));
            
            const cardEl = e.currentTarget;
            cardEl.classList.add('active');
            
            currentProximity = cardEl.getAttribute('data-prox');
            document.getElementById('neighborhood-val').textContent = cardEl.querySelector('span').textContent;
            
            calculateValuation();
        });
    });

    // Advanced Drawer Toggle
    const advancedToggle = document.getElementById('toggle-advanced-btn');
    const advancedDrawer = document.getElementById('advanced-drawer');
    const advancedChevron = document.getElementById('advanced-chevron');
    
    advancedToggle.addEventListener('click', () => {
        const isOpen = advancedDrawer.classList.toggle('open');
        advancedChevron.classList.toggle('open', isOpen);
    });

    // Advanced Coordinate inputs synchronisation
    const latInput = document.getElementById('latitude');
    const lngInput = document.getElementById('longitude');
    const houseInput = document.getElementById('households');
    const popInput = document.getElementById('population');

    const updateCoordsFromInputs = () => {
        const lat = parseFloat(latInput.value);
        const lng = parseFloat(lngInput.value);
        if (!isNaN(lat) && !isNaN(lng)) {
            marker.setLatLng([lat, lng]);
            map.setView([lat, lng], map.getZoom());
            calculateValuation();
        }
    };

    latInput.addEventListener('change', updateCoordsFromInputs);
    lngInput.addEventListener('change', updateCoordsFromInputs);
    houseInput.addEventListener('change', calculateValuation);
    popInput.addEventListener('change', calculateValuation);

    // Modal windows toggles
    setupModal('open-csv-btn', 'close-csv-btn', 'csv-modal');
    setupModal('open-charts-btn', 'close-charts-btn', 'charts-modal');

    // Batch prediction elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('csv-file-input');

    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    document.getElementById('remove-file-btn').addEventListener('click', clearFileSelection);
    document.getElementById('run-batch-btn').addEventListener('click', processBatchPrediction);
}

// Map BHK settings to form fields helper
function syncBhkToForm(bhkKey) {
    const config = BHK_CONFIGS[bhkKey];
    document.getElementById('households').value = config.households;
    document.getElementById('population').value = config.population;
}

// Modal show / hide helpers
function setupModal(triggerId, closeId, modalId) {
    const trigger = document.getElementById(triggerId);
    const close = document.getElementById(closeId);
    const modal = document.getElementById(modalId);

    trigger.addEventListener('click', () => {
        modal.classList.add('open');
        if (modalId === 'charts-modal') {
            setTimeout(() => renderChart(featureImportances), 150);
        }
    });
    
    close.addEventListener('click', () => modal.classList.remove('open'));
    
    // click outside to close
    modal.addEventListener('click', (e) => {
        if (e.target === modal) modal.classList.remove('open');
    });
}

// 3. Estimate Price API Request
async function calculateValuation() {
    const monthlyIncome = parseFloat(document.getElementById('monthly_income').value);
    const age = parseInt(document.getElementById('property_age').value);
    
    // Coordinates
    const lat = parseFloat(document.getElementById('latitude').value);
    const lng = parseFloat(document.getElementById('longitude').value);
    
    // Read from advanced parameters or use configurations
    const households = parseInt(document.getElementById('households').value);
    const population = parseInt(document.getElementById('population').value);
    
    // Determine rooms and bedrooms based on current BHK
    const config = BHK_CONFIGS[currentBhk];
    const totalRooms = config.total_rooms;
    const totalBedrooms = config.total_bedrooms;

    if (isNaN(lat) || isNaN(lng)) return;

    // Convert Monthly income in Rupees to Annual income in Lakhs
    // Formula: annual_lakhs = (monthly * 12) / 100,000
    const annualIncomeLakhs = (monthlyIncome * 12) / 100000;

    const payload = {
        longitude: lng,
        latitude: lat,
        housing_median_age: age,
        total_rooms: totalRooms,
        total_bedrooms: totalBedrooms,
        population: population,
        households: households,
        median_income: annualIncomeLakhs,
        lake_proximity: currentProximity
    };

    document.getElementById('price-number').textContent = "---";

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || "Estimation failure");
        }

        const data = await response.json();
        const price = data.predicted_price;

        document.getElementById('price-number').textContent = price.toFixed(2);
        
        // Crore display
        const crores = price / 100;
        document.getElementById('price-crore-display').textContent = crores.toFixed(3);

    } catch (e) {
        console.error("Valuation failed:", e);
        document.getElementById('price-number').textContent = "Error";
    }
}

// 4. Batch Predict functions
function handleFileSelect(file) {
    if (!file.name.endsWith(".csv")) {
        alert("Please upload a valid CSV file.");
        return;
    }
    
    document.getElementById('file-name').textContent = file.name;
    document.getElementById('file-size').textContent = `${(file.size / 1024).toFixed(1)} KB`;
    document.getElementById('drop-zone').style.display = 'none';
    document.getElementById('file-selected-info').style.display = 'flex';
    document.getElementById('run-batch-btn').disabled = false;
    
    const reader = new FileReader();
    reader.onload = function(e) {
        batchData = csvToJson(e.target.result);
    };
    reader.readAsText(file);
}

function clearFileSelection() {
    batchData = null;
    document.getElementById('drop-zone').style.display = 'block';
    document.getElementById('file-selected-info').style.display = 'none';
    document.getElementById('run-batch-btn').disabled = true;
    document.getElementById('download-batch-btn').style.display = 'none';
    document.getElementById('batch-preview-wrapper').style.display = 'none';
    document.getElementById('csv-file-input').value = '';
    
    clearBatchMarkers();
}

async function processBatchPrediction() {
    if (!batchData || batchData.length === 0) return;
    
    const btn = document.getElementById('run-batch-btn');
    btn.disabled = true;
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Valuing...`;
    
    try {
        const response = await fetch('/api/predict_batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(batchData)
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || "Batch prediction failed");
        }
        
        const data = await response.json();
        const predictions = data.predictions;
        
        const predictedBatchData = batchData.map((row, idx) => {
            return { ...row, median_house_value: predictions[idx] };
        });
        
        // Show output preview
        renderPreviewTable(predictedBatchData.slice(0, 5));
        
        // Plot circle indicators on the map
        plotBatchMarkers(predictedBatchData);
        
        // Create CSV export file link
        const csvContent = jsonToCsv(predictedBatchData);
        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const downloadBtn = document.getElementById('download-batch-btn');
        downloadBtn.href = url;
        downloadBtn.setAttribute('download', `bhopal_valuations_${Date.now()}.csv`);
        downloadBtn.style.display = 'inline-flex';
        
        // Minimize/close modal to see map results automatically
        setTimeout(() => {
            document.getElementById('csv-modal').classList.remove('open');
        }, 1200);

    } catch (e) {
        console.error("Batch predict failed:", e);
        alert(`Error running batch: ${e.message}`);
    } finally {
        btn.disabled = false;
        btn.innerHTML = `<i class="fa-solid fa-circle-play"></i> Run Predictions`;
    }
}

// Map plotting batch coordinates
let batchLayerGroup = null;

function plotBatchMarkers(records) {
    clearBatchMarkers();
    
    batchLayerGroup = L.layerGroup().addTo(map);
    
    records.forEach(row => {
        const lat = parseFloat(row.latitude);
        const lng = parseFloat(row.longitude);
        const price = parseFloat(row.median_house_value);
        
        if (isNaN(lat) || isNaN(lng) || isNaN(price)) return;
        
        let color = '#10b981'; // Green <50L
        if (price >= 200) color = '#f59e0b'; // Gold >2Crore
        else if (price >= 100) color = '#ec4899'; // Purple >1Crore
        else if (price >= 50) color = '#3b82f6'; // Blue >50L
        
        const circle = L.circleMarker([lat, lng], {
            radius: 7,
            fillColor: color,
            color: '#fff',
            weight: 1.5,
            opacity: 0.9,
            fillOpacity: 0.75
        });
        
        circle.bindPopup(`
            <div class="map-popup-custom">
                <strong>₹${price.toFixed(2)} Lakhs</strong><br>
                Income: ${row.median_income} Lakhs/yr<br>
                Rooms: ${row.total_rooms} | Age: ${row.housing_median_age} yr<br>
                Proximity: ${row.lake_proximity}
            </div>
        `);
        
        batchLayerGroup.addLayer(circle);
    });
    
    // Autofit map view
    if (records.length > 0) {
        const bounds = L.latLngBounds(records.map(r => [parseFloat(r.latitude), parseFloat(r.longitude)]).filter(c => !isNaN(c[0]) && !isNaN(c[1])));
        if (bounds.isValid()) {
            map.fitBounds(bounds);
        }
    }
}

function clearBatchMarkers() {
    if (batchLayerGroup) {
        map.removeLayer(batchLayerGroup);
        batchLayerGroup = null;
    }
}

function renderPreviewTable(rows) {
    const table = document.getElementById('preview-table');
    const thead = table.querySelector('thead');
    const tbody = table.querySelector('tbody');
    
    thead.innerHTML = '';
    tbody.innerHTML = '';
    
    const headers = Object.keys(rows[0]);
    const headerRow = document.createElement('tr');
    headers.forEach(h => {
        const th = document.createElement('th');
        th.textContent = h.replace('_', ' ');
        headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    
    rows.forEach(row => {
        const tr = document.createElement('tr');
        headers.forEach(h => {
            const td = document.createElement('td');
            if (h === 'median_house_value') {
                td.innerHTML = `<strong class="text-green">₹${parseFloat(row[h]).toFixed(2)} L</strong>`;
            } else {
                td.textContent = row[h];
            }
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    
    document.getElementById('batch-preview-wrapper').style.display = 'block';
}

// Helper conversions
function csvToJson(csvText) {
    const lines = csvText.split(/\r?\n/).filter(l => l.trim() !== "");
    if (lines.length < 2) return [];
    
    const headers = lines[0].split(',').map(h => h.trim());
    const json = [];
    
    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',').map(v => v.trim());
        if (values.length !== headers.length) continue;
        
        const obj = {};
        for (let j = 0; j < headers.length; j++) {
            const val = values[j];
            obj[headers[j]] = isNaN(val) || val === "" ? val : parseFloat(val);
        }
        json.push(obj);
    }
    return json;
}

function jsonToCsv(jsonArray) {
    if (jsonArray.length === 0) return "";
    const headers = Object.keys(jsonArray[0]);
    const csvRows = [headers.join(",")];
    
    for (const row of jsonArray) {
        const values = headers.map(h => {
            const val = row[h];
            return typeof val === 'string' ? `"${val}"` : val;
        });
        csvRows.push(values.join(","));
    }
    return csvRows.join("\n");
}

// 5. Chart rendering
function renderChart(importances) {
    const ctx = document.getElementById('importanceChart').getContext('2d');
    
    const data = importances || {
        "median_income": 0.4428,
        "lake_proximity (Bhojtal)": 0.1611,
        "rooms_per_household": 0.0892,
        "longitude": 0.0814,
        "latitude": 0.0754,
        "housing_median_age": 0.0461,
        "bedrooms_per_room": 0.0382,
        "population_per_household": 0.0305,
        "total_rooms": 0.0125,
        "population": 0.0118,
        "households": 0.0110
    };
    
    const sorted = Object.entries(data).sort((a, b) => b[1] - a[1]);
    const labels = sorted.map(item => item[0].replace('_', ' ').replace('lake_', 'Lake: '));
    const values = sorted.map(item => item[1] * 100);

    if (importanceChart) importanceChart.destroy();

    importanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Attribute Weight (%)',
                data: values,
                backgroundColor: 'rgba(139, 92, 246, 0.65)',
                borderColor: '#8b5cf6',
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#64748b' }
                },
                y: {
                    grid: { display: false },
                    ticks: {
                        color: '#f1f5f9',
                        font: { family: 'Plus Jakarta Sans', size: 10 }
                    }
                }
            }
        }
    });
}
